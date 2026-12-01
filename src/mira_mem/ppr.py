"""Query-guided multi-seed fact-graph PPR, adapted independently from ViTA-HG."""
from datetime import date
import numpy as np
from .temporal import date_bounds

TIME_FOCUS = ("latest", "earliest", "change")


def _day(value, last):
    """Ordinal day of a stated date at its first (or last) day of precision; None when absent."""
    if not value:
        return None
    try:
        return date.fromisoformat(date_bounds(value)[1 if last else 0]).toordinal()
    except (TypeError, ValueError):
        return None


def _valid_days(fact):
    """(first, last) ordinal day of the event time a fact states; (None, None) when it states none.
    A one-sided interval is dated by the bound the dialogue gave."""
    valid = fact.get("valid_time") or {}
    if valid.get("date"):
        return _day(valid["date"], False), _day(valid["date"], True)
    start, end = valid.get("start"), valid.get("end")
    return _day(start or end, False), _day(end or start, True)


def _observed_in(fact, lo, hi):
    return any(e.get("observed_date") and date_bounds(e["observed_date"])[0] <= hi
               and date_bounds(e["observed_date"])[1] >= lo for e in fact["evidence"])


def in_window(fact, window):
    if not window:
        return True
    lo, hi = window["start"], window["end"]
    if window.get("basis") == "observed":
        return _observed_in(fact, lo, hi)
    valid = fact.get("valid_time") or {}
    if valid.get("date"):
        start, end = date_bounds(valid["date"])
        return start <= hi and end >= lo
    if valid.get("start") or valid.get("end"):
        start = date_bounds(valid["start"])[0] if valid.get("start") else "0001-01-01"
        end = date_bounds(valid["end"])[1] if valid.get("end") else "9999-12-31"
        return start <= hi and end >= lo
    # Most facts state no event time. When the dialogue gives none, the time it was said is the best
    # available estimate; excluding such facts would empty retrieval.
    return _observed_in(fact, lo, hi)


class FactTable:
    """The fact graph as arrays, in the order of the given dicts: entity positions, each fact's endpoint
    positions and its vector. Build it once per graph revision and pass it to every query.

    Episodes and turns add star-expanded provenance nodes (entity -- provenance node) so a fact can be
    reached through a shared episode or turn even when neither endpoint is a seed."""
    def __init__(self, entities, facts, episodes=None, turns=None, prov_weight=0.5):
        self.entity_ids = list(entities)
        self.positions = {eid: i for i, eid in enumerate(self.entity_ids)}
        self.facts = list(facts.values())
        self.u = np.array([self.positions[f["subject_id"]] for f in self.facts], dtype=np.intp)
        self.v = np.array([self.positions[f["object_id"]] for f in self.facts], dtype=np.intp)
        self.vectors = np.asarray([f["vector"] for f in self.facts]) if self.facts else None
        self.n_fact_edges = len(self.facts)
        self.episode_ids = list(episodes or {})
        self.turn_ids = list(turns or {})
        self.n_nodes = len(self.entity_ids) + len(self.episode_ids) + len(self.turn_ids)
        self.prov_weight = float(prov_weight)
        self._build(episodes or {}, turns or {})

    def _build(self, episodes, turns):
        if self.vectors is None:
            self.prop_u, self.prop_v = self.u, self.v
            self.prop_vectors, self.edge_facts = None, []
            self.edge_first = self.edge_last = np.zeros(0)
            return
        dim = self.vectors.shape[1]
        prop_u = [self.u]
        prop_v = [self.v]
        prop_vec = [self.vectors]
        edge_facts = list(self.facts)
        episode_positions = {eid: len(self.entity_ids) + i for i, eid in enumerate(self.episode_ids)}
        for eid in self.episode_ids:
            episode = episodes[eid]
            vector = episode.get("vector")
            members = sorted({self.positions[b["entity_id"]] for b in episode.get("bindings", [])
                              if b.get("entity_id") in self.positions})
            if vector is None or len(vector) != dim or not members:
                continue
            node = episode_positions[eid]
            vector = np.asarray(vector, dtype=np.float32) * self.prov_weight
            evidence = [{"observed_date": turns[t].get("date")}
                        for t in episode.get("source_turn_ids", [])
                        if t in turns and turns[t].get("date")]
            pseudo = {"id": eid, "evidence": evidence, "valid_time": None}
            for member in members:
                prop_u.append(np.array([member], np.intp))
                prop_v.append(np.array([node], np.intp))
                prop_vec.append(vector[None, :])
                edge_facts.append(pseudo)
        turn_positions = {tid: len(self.entity_ids) + len(self.episode_ids) + i
                          for i, tid in enumerate(self.turn_ids)}
        members_by_turn, vectors_by_turn = {}, {}
        for fact in self.facts:
            for ev in fact.get("evidence", []):
                tid = ev.get("source_turn_id")
                if tid not in turn_positions:
                    continue
                members_by_turn.setdefault(tid, set()).update(
                    (self.positions[fact["subject_id"]], self.positions[fact["object_id"]]))
                vectors_by_turn.setdefault(tid, []).append(np.asarray(fact["vector"], dtype=np.float32))
        for tid, members in members_by_turn.items():
            vector = np.stack(vectors_by_turn[tid]).mean(axis=0)
            vector /= max(float(np.linalg.norm(vector)), 1e-12)
            vector = (vector * self.prov_weight).astype(np.float32)
            node = turn_positions[tid]
            date = turns[tid].get("date")
            pseudo = {"id": tid, "evidence": [{"observed_date": date}] if date else [], "valid_time": None}
            for member in sorted(members):
                prop_u.append(np.array([member], np.intp))
                prop_v.append(np.array([node], np.intp))
                prop_vec.append(vector[None, :])
                edge_facts.append(pseudo)
        self.prop_u = np.concatenate(prop_u)
        self.prop_v = np.concatenate(prop_v)
        self.prop_vectors = np.concatenate(prop_vec)
        self.edge_facts = edge_facts
        self._build_times()

    def _build_times(self):
        """Each edge's earliest and latest time as a position in the dialogue's span (0 first day, 1 last).

        A fact that states its event time (valid_time) is placed by it: the start for "earliest", the
        end for "latest". Other facts, the large majority, are placed by when they were
        said: their first and last mention. This is the fallback in_window uses for a time window.
        A provenance edge takes its turn's or episode's dates. Positions are clipped to the dialogue's
        span, so an event from years before the first session sits at 0 without compressing the scale
        of everything said during the dialogue. Edges without any date sit at 0.5, neutral under
        either time focus."""
        first, last, observed = [], [], []
        for item in self.edge_facts:
            said_first = [d for e in item.get("evidence", []) for d in (_day(e.get("observed_date"), False),) if d]
            said_last = [d for e in item.get("evidence", []) for d in (_day(e.get("observed_date"), True),) if d]
            observed += said_first + said_last
            valid_first, valid_last = _valid_days(item)
            first.append(valid_first or (min(said_first) if said_first else np.nan))
            last.append(valid_last or (max(said_last) if said_last else np.nan))
        first, last = np.asarray(first, dtype=np.float64), np.asarray(last, dtype=np.float64)
        known = np.asarray(observed, dtype=np.float64) if observed else np.r_[first[np.isfinite(first)],
                                                                              last[np.isfinite(last)]]
        lo, hi = (known.min(), known.max()) if len(known) else (0.0, 0.0)
        span = hi - lo
        def position(days):
            pos = np.clip((days - lo) / span, 0.0, 1.0) if span > 0 else np.zeros_like(days)
            return np.where(np.isfinite(days), pos, 0.5)
        self.edge_first, self.edge_last = position(first), position(last)


def query_guided_ppr(entities, facts, terminals, query_vector, settings, window=None, table=None,
                     time_focus=None):
    """Seeded PPR over facts (plus provenance nodes); returns the fact_k facts with the most flow.

    time_focus "latest"/"earliest" multiplies every transition by exp(+/- recency_weight * position)
    of the edge's latest/earliest time: a normalised exponential time decay that steers flow among
    otherwise similar facts (an older and a newer stance of the same person). "change" leaves the
    walk unbiased and keeps both the earliest and the latest relevant fact. A time_window remains a
    hard filter."""
    table = table or FactTable(entities, facts)
    n, positions = table.n_nodes, table.positions
    usable = {eid: w for eid, w in terminals.items() if eid in positions and w > 0}
    if not usable:
        return {"facts": [], "iterations": 0, "terminals": {}, "mass": 0.0}
    if table.prop_vectors is None or not len(table.prop_u):
        return {"facts": [], "iterations": 0, "terminals": usable, "mass": 1.0}
    if window:
        eligible = np.fromiter((in_window(f, window) for f in table.edge_facts), bool, len(table.edge_facts))
    else:
        eligible = np.ones(len(table.edge_facts), bool)
    fact_eligible = eligible[:table.n_fact_edges]
    if not fact_eligible.any():
        return {"facts": [], "iterations": 0, "terminals": usable, "mass": 1.0}
    seed = np.zeros(n)
    for eid, weight in usable.items():
        seed[positions[eid]] = weight
    seed /= seed.sum()
    rows = np.flatnonzero(eligible)
    m = len(rows)
    u, v = table.prop_u[rows], table.prop_v[rows]
    src, dst = np.r_[u, v], np.r_[v, u]
    relevance = table.prop_vectors[rows] @ query_vector
    degree = np.bincount(src, minlength=n)
    logits = np.r_[relevance, relevance] / settings.ppr_tau - settings.ppr_beta * np.log1p(degree[dst])
    gamma = float(getattr(settings, "recency_weight", 0.0))
    if time_focus in ("latest", "earliest") and gamma:
        position = table.edge_last[rows] if time_focus == "latest" else table.edge_first[rows]
        bias = gamma * (position if time_focus == "latest" else -position)
        logits = logits + np.r_[bias, bias]
    # Softmax over each node's outgoing edges, all nodes at once.
    peak = np.full(n, -np.inf)
    np.maximum.at(peak, src, logits)
    weights = np.exp(logits - peak[src])
    probability = weights / np.bincount(src, weights=weights, minlength=n)[src]
    dangling = degree == 0
    rank = seed.copy()
    for iteration in range(1, 101):
        arrived = np.bincount(dst, weights=rank[src] * probability, minlength=n)
        updated = settings.ppr_alpha * seed + (1 - settings.ppr_alpha) * (arrived + rank[dangling].sum() * seed)
        delta = np.abs(updated - rank).sum()
        rank = updated
        if delta < 1e-6:
            break
    fact_rows = np.flatnonzero(fact_eligible)
    n_fact = len(fact_rows)
    forward, backward = probability[:m].copy(), probability[m:].copy()
    loops = u == v
    forward[loops] = backward[loops] = probability[:m][loops] + probability[m:][loops]
    flow = (1 - settings.ppr_alpha) * (rank[u[:n_fact]] * forward[:n_fact]
                                       + rank[v[:n_fact]] * backward[:n_fact])
    fact_relevance = relevance[:n_fact]
    # Every fact the walk reaches is a candidate, ranked by the flow through it.
    candidates = np.flatnonzero(flow > 0).tolist()
    candidates.sort(key=lambda i: (-flow[i], -fact_relevance[i], table.facts[fact_rows[i]]["id"]))
    k = settings.fact_k
    chosen = candidates[:k]
    if time_focus == "change" and candidates:
        # Both ends of the change, from the strongest candidates, replace the weakest chosen facts.
        pool = candidates[:max(3 * k, 10)]
        first_pos, last_pos = table.edge_first[fact_rows], table.edge_last[fact_rows]
        ends = list(dict.fromkeys([min(pool, key=lambda i: (first_pos[i], -flow[i])),
                                   max(pool, key=lambda i: (last_pos[i], flow[i]))]))
        rest = [i for i in chosen if i not in ends]
        chosen = sorted(ends + rest[:max(0, k - len(ends))], key=candidates.index)
    ranked = [{**table.facts[fact_rows[i]], "flow": float(flow[i]), "relevance": float(fact_relevance[i])}
              for i in chosen]
    return {"facts": ranked, "iterations": iteration, "terminals": usable, "mass": float(rank.sum()),
            "k": len(ranked), "candidates": len(candidates), "time_focus": time_focus}
