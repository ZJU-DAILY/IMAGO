"""Query matching/QGPP and FAISS visual recall select full provenance interactions."""
import json
import copy
import re
import time
from datetime import date
import numpy as np
from .prompts import PLANNER
from .context import planner_parts, provenance_context, message_text, echo_context, session_pending
from .matching import NativeMatcher
from .ppr import FactTable, query_guided_ppr, TIME_FOCUS
from .plan_repair import simplify_plan
from .util import normalize, stable_id
from .vision import image_view
from .index import CosineIndex
from .visual_retrieval import retrieve_visual
from .speakers import dialogue_message

RETRIEVAL_VERSION = "timeline-recency-zfusion-v11"


def plan_texts(plan, current):
    """Texts retrieval will embed for this plan: vertices, edges, relevance and visual-context queries."""
    texts = [current.get("user"), plan.get("need"), plan.get("query")]
    texts += [v.get("text") for v in plan.get("vertices", [])]
    texts += [e.get("text") for e in plan.get("hyperedges", [])]
    texts += [item.get("text_query") for item in plan.get("visual_items", [])]
    return list(dict.fromkeys(t for t in texts if isinstance(t, str) and t.strip()))


def validate_plan(raw, question, image_ids=()):
    if not isinstance(raw, dict):
        raise ValueError("Planner must return a JSON object")
    vertices, edges = raw.get("vertices"), raw.get("hyperedges")
    if not isinstance(vertices, list) or not vertices or not isinstance(edges, list) or not edges:
        raise ValueError("Planner must return a nonempty query hypergraph")
    if any(not isinstance(v, dict) or not isinstance(v.get("id"), str) or not v["id"].strip()
           or not isinstance(v.get("text"), str) or not v["text"].strip() for v in vertices):
        raise ValueError("Invalid query vertices")
    ids = [v["id"] for v in vertices]
    if len(set(ids)) != len(ids):
        raise ValueError("Invalid query vertices")
    if any(not isinstance(e, dict) or not isinstance(e.get("id"), str)
           or not e["id"].strip() or not isinstance(e.get("vertices"), list) for e in edges):
        raise ValueError("Invalid query incidence")
    edge_ids = [e["id"] for e in edges]
    if len(set(edge_ids)) != len(edge_ids):
        raise ValueError("Invalid query incidence")
    # Providers may repeat a declared vertex object instead of its string ID.
    # Canonicalize only explicit known references, preserving an audit trail;
    # never infer an ID from a name or accept conflicting reference text.
    declared = {item["id"]: item for item in edges + vertices}
    reference_normalization = []
    normalized_edges = []
    for edge in edges:
        refs = []
        for position, ref in enumerate(edge["vertices"]):
            if isinstance(ref, dict):
                rid = ref.get("id")
                if (set(ref) - {"id", "text"} or not isinstance(rid, str) or rid not in declared
                        or ("text" in ref and ref["text"] != declared[rid].get("text"))):
                    raise ValueError("Invalid query incidence reference")
                reference_normalization.append({"edge_id": edge["id"], "position": position,
                                                "from": copy.deepcopy(ref), "to": rid})
                refs.append(rid)
            elif isinstance(ref, str):
                refs.append(ref)
            else:
                raise ValueError("Invalid query incidence reference")
        normalized_edges.append({**edge, "vertices": refs})
    if reference_normalization:
        raw = copy.deepcopy(raw)
        edges = raw["hyperedges"] = normalized_edges
        raw["incidence_reference_normalization"] = reference_normalization
    # Some planners explicitly compose an edge from named earlier edges.
    # Resolve that DAG to the union of its declared vertices, without an LLM
    # repair or guessing any missing entity. Cycles/unknown references fail.
    normalization = []
    if any(v not in ids for e in edges for v in e.get("vertices", [])):
        edge_ids = [e.get("id") for e in edges]
        if len(set(edge_ids)) != len(edge_ids) or any(not isinstance(e, str) for e in edge_ids):
            raise ValueError("Invalid query incidence")
        edge_map = {e["id"]: e for e in edges}
        def expand(ref, visited):
            if ref in ids:
                return [ref]
            if ref not in edge_map or ref in visited:
                raise ValueError("Invalid query incidence")
            return [v for child in edge_map[ref].get("vertices", []) for v in expand(child, visited | {ref})]
        raw = copy.deepcopy(raw)
        edges = raw["hyperedges"]
        for edge in edges:
            previous = edge["vertices"]
            resolved = list(dict.fromkeys(v for ref in previous for v in expand(ref, {edge["id"]})))
            if resolved != previous:
                normalization.append({"edge_id": edge["id"], "from": previous, "to": resolved})
                edge["vertices"] = resolved
        if normalization:
            raw["incidence_normalization"] = normalization
    # An open-ended subquestion may have no known entity anchor. It cannot
    # participate in incidence matching; keep its text in the background query but
    # omit the empty edge instead of inventing an entity or issuing a repair call.
    empty_edges = [e for e in edges if e.get("vertices") == []]
    if empty_edges and len(empty_edges) < len(edges):
        raw = copy.deepcopy(raw)
        raw["dropped_empty_hyperedges"] = empty_edges
        edges = raw["hyperedges"] = [e for e in raw["hyperedges"] if e.get("vertices") != []]
    if any(not e.get("vertices") or any(v not in ids for v in e["vertices"]) for e in edges):
        raise ValueError("Invalid query incidence")
    window = raw.get("time_window")
    if window:
        date.fromisoformat(window["start"])
        date.fromisoformat(window["end"])
        if window["end"] < window["start"] or window.get("basis") not in ("valid", "observed"):
            raise ValueError("Invalid temporal window")
    # Route is an execution policy, not a planner decision. Older plans remain readable.
    background_query = raw.get("background_query", question)
    if not isinstance(background_query, str) or not background_query.strip():
        raise ValueError("background_query must be a nonempty string")
    visuals = raw.get("visual_queries") or []
    if not isinstance(visuals, list) or any(not isinstance(x, str) for x in visuals):
        raise ValueError("Invalid visual queries")
    items = raw.get("visual_items")
    if items is None:
        # Compatibility for saved plans; new prompts produce explicit per-item bindings.
        items = ([{"id": "v1", "text_query": question,
                   "visual_queries": visuals, "query_image_ids": list(image_ids)}]
                 if visuals or image_ids else [])
    if not isinstance(items, list):
        raise ValueError("Invalid visual items")
    seen = set()
    cleaned = []
    discarded_bindings = []
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str) or item["id"] in seen:
            raise ValueError("Invalid visual item ID")
        seen.add(item["id"])
        text = item.get("text_query")
        descriptions, attached = item.get("visual_queries", []), item.get("query_image_ids", [])
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Visual item needs sending-context query text")
        if not isinstance(descriptions, list) or any(not isinstance(v, str) or not v.strip() for v in descriptions):
            raise ValueError(
                f"visual_items[{item['id']}].visual_queries must contain nonempty "
                "appearance-description STRINGS, or be []. Image IDs and objects are "
                "not descriptions. Put CURRENT image ID strings only in query_image_ids; "
                "do not bind historical images there.")
        if not isinstance(attached, list) or any(not isinstance(v, str) for v in attached):
            raise ValueError("Invalid query image bindings")
        # Cache captions can tempt the planner to bind an older image as an
        # input query image. Keep text-based recall for that item, but never
        # load pixels that were not attached to the current user message.
        discarded_bindings.extend({"item_id": item["id"], "image_id": iid,
                                   "reason": "not_current_attachment"}
                                  for iid in dict.fromkeys(attached) if iid not in image_ids)
        attached = [iid for iid in attached if iid in image_ids]
        cleaned.append({"id": item["id"], "text_query": text,
                        "visual_queries": list(dict.fromkeys(descriptions)),
                        "query_image_ids": list(dict.fromkeys(attached))})
    # Soft temporal preference for fact ranking; an unknown value means none (never a retry).
    focus = raw.get("time_focus")
    focus = focus.strip().lower() if isinstance(focus, str) else None
    if focus not in TIME_FOCUS:
        focus = None
    return {**raw, "query": question, "background_query": background_query.strip(),
            "route": "both", "time_window": window, "time_focus": focus,
            "vertices": [{"id": v["id"], "text": v["text"]} for v in vertices],
            "visual_queries": visuals, "visual_items": cleaned,
            "discarded_query_image_bindings": discarded_bindings}


class Retriever:
    def __init__(self, store, gateway, emb, images, settings, echo=None):
        self.store, self.gateway, self.emb, self.images, self.settings = store, gateway, emb, images, settings
        if settings.echo_enabled and echo is None:
            raise ValueError("echo_enabled requires a trained ECHO model (echo.runtime.EchoBackground).")
        self.echo = echo
        self._reset_indexes()

    def _reset_indexes(self):
        self._revision, self._graph, self._fact_table = None, None, None
        self.entity_index, self.episode_index, self.visual_index = CosineIndex(), CosineIndex(), CosineIndex()
        self.visual_rows = {}
        self.sending_index, self.sending_rows = CosineIndex(), {}
        self.matcher = None

    def _update_indexes(self, changes):
        entity_rows, episode_rows, visual_rows, sending = [], [], [], []
        for kind, key, row in changes:
            if kind == "entity":
                if "vector" in row:
                    entity_rows.append((key, row["vector"]))
            elif kind == "episode":
                if "vector" in row:
                    episode_rows.append((key, row["vector"]))
            elif kind == "image":
                for crop in [{"id": row["root_id"], "vector": row["vector"], "labels": ["whole image"]}] + row["crops"]:
                    self.visual_rows[crop["id"]] = {"image_id": row["id"], "crop_id": crop["id"],
                        "origin_turn": row["turn_id"], "labels": crop["labels"]}
                    visual_rows.append((crop["id"], crop["vector"]))
                turn = self.store.get("turn", row["turn_id"])
                if turn and turn.get(row["role"], "").strip():
                    text = message_text(dialogue_message(turn, row["role"]), [])
                    sending.append((row["id"], text))
                    self.sending_rows[row["id"]] = {"image_id": row["id"], "origin_turn": row["turn_id"],
                                                   "crop_id": row["root_id"], "via": "sending_context"}
        self.entity_index.upsert(entity_rows)
        self.episode_index.upsert(episode_rows)
        self.visual_index.upsert(visual_rows)
        if sending:
            vectors = self.emb.text([text for _, text in sending])
            self.sending_index.upsert((iid, vector) for (iid, _), vector in zip(sending, vectors))

    def graph(self):
        if self._graph is not None and self._revision == self.store.revision:
            return self._graph
        try:
            if self._graph is None:
                graph = self.store.graph()
                changes = [(kind, key, row) for kind, rows in graph.items() for key, row in rows.items()]
            else:
                graph = self._graph
                changes = self.store.graph_changes(self._revision)
                for kind, key, data in changes:
                    graph[kind][key] = data
            self._update_indexes(changes)
            matcher = NativeMatcher(graph["entity"], graph["episode"])
            self._graph, self.matcher = graph, matcher
            self._revision = self.store.revision
        except Exception:
            # An API failure can interrupt index updates after some rows changed.
            # Rebuild all views on retry; never publish a partially indexed revision.
            self._reset_indexes()
            raise
        return self._graph

    def fact_table(self, graph):
        """The fact graph as PPR arrays, built once per memory revision instead of once per question."""
        if self._fact_table is None or self._fact_table[0] != self._revision:
            episodes = graph.get("episode") if self.settings.ppr_prov_weight > 0 else None
            turns = {t["id"]: t for t in self.store.all("turn")} if episodes else None
            self._fact_table = (self._revision, FactTable(graph["entity"], graph["fact"], episodes, turns,
                                                          self.settings.ppr_prov_weight))
        return self._fact_table[1]

    def _plan(self, current, planner_input):
        """Retry malformed plans against the same input; never guess missing anchors."""
        problem = None
        for attempt in range(3):
            system = PLANNER
            if problem is not None:
                system += (
                    f"\n\nOUTPUT VALIDATION RETRY {attempt}/2\n"
                    f"Validation error: {problem}\n"
                    "Return the complete corrected plan for the original input. "
                    "Fix the field named in the validation error; preserve valid fields."
                )
            raw = None
            try:
                raw = self.gateway.complete("planner", system, planner_input)
                plan = validate_plan(raw, current["user"],
                                     [a["id"] for a in current["user_images"]])
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                problem = f"{type(exc).__name__}: {exc}"
                identifier = stable_id("planner_attempt", current["id"], system, planner_input)
                self.store.put("planner_attempt", identifier, {
                    "id": identifier, "turn_id": current["id"], "attempt": attempt + 1,
                    "status": "invalid", "error": problem, "raw": raw,
                    "system_prompt": system})
                if attempt == 2:
                    raise ValueError("Planner failed validation after 3 attempts: " + problem) from exc
                continue
            return plan, attempt + 1

    def retrieve(self, current, pending, answering=False):
        """Always retrieve facts; also run ECHO when answering with a trained model.

        The planner supplies a shared query graph and a dedicated background query.
        Factual PPR ranks by the user text together with the planner's `need`, seeded by the
        matched entities. An empty community never suppresses factual recall.
        Construction continues to use factual evidence only.
        """
        start = time.perf_counter()
        pending = session_pending(current, pending)
        current_views = self.images.visible([a["id"] for a in current["user_images"]])
        pending_views = [v for p in pending for v in p.get("image_views", [])]
        planner_input = planner_parts(current, pending, current_views)
        plan, planner_attempts = self._plan(current, planner_input)
        planning_seconds = time.perf_counter() - start
        graph = self.graph()
        # Every text this plan needs embedded, in one batched call; later lookups hit the cache.
        self.emb.text(plan_texts(plan, current))
        plan, hypergraph_repair = simplify_plan(plan, graph["entity"], graph["episode"], self.emb)
        match = self.matcher.match(plan, self.emb, self.settings)
        provenance = {}
        def cite(tid, reason):
            provenance.setdefault(tid, [])
            if reason not in provenance[tid]:
                provenance[tid].append(reason)
        # Fact relevance combines the user's words with the planner's statement of what the answer
        # needs: a question such as "What is shown in the provided image?" carries no content alone.
        relevance_texts = [t for t in (current["user"], plan.get("need")) if isinstance(t, str) and t.strip()]
        if relevance_texts:
            query_vec = np.asarray(self.emb.text(relevance_texts), dtype=np.float32).mean(axis=0)
            query_vec /= max(float(np.linalg.norm(query_vec)), 1e-12)
        else:
            query_vec = np.zeros(self.emb.dim, dtype=np.float32)
        if not match["terminals"] and graph["entity"]:
            k = self.settings.match_k
            hits = self.entity_index.search(self.emb.text([v["text"] for v in plan["vertices"]]), k)
            candidates = {}
            for row in hits:
                for key, score in row:
                    candidates[key] = max(score, candidates.get(key, -1))
            top = sorted(candidates, key=lambda k: (-candidates[k], k))[:k]
            weights = np.exp((np.asarray([candidates[k] for k in top]) - max(candidates.values())) / .1)
            weights /= weights.sum()
            match["terminals"] = dict(zip(top, map(float, weights)))
            match["source"] = "entity_similarity_fallback"
        # Speakers stay seeds: a fact whose other endpoint is the answer itself (for example
        # "Maya suggested the title 'The Quiet Oven'") is reachable only through the speaker.
        ppr = query_guided_ppr(graph["entity"], graph["fact"], match["terminals"], query_vec,
                               self.settings, plan["time_window"], table=self.fact_table(graph),
                               time_focus=plan.get("time_focus"))
        facts = ppr["facts"]
        for fact in facts:
            for ev in fact["evidence"]:
                cite(ev["source_turn_id"], {"kind": "fact", "id": fact["id"]})

        visual_hits, visual_trace = retrieve_visual(self, plan, current, graph)
        selected_images = {h["image_id"] for h in visual_hits}
        fact_entities = {f[k] for f in facts for k in ("subject_id", "object_id")}
        named = {eid for eid, e in graph["entity"].items()
                 if any(re.search(r"(?<!\w)" + re.escape(normalize(n)) + r"(?!\w)", normalize(current["user"]))
                        for n in [e["name"]] + e.get("aliases", []))}
        # Graph-linked originals are added, never discarded by a context/image budget.
        for link in graph["alignment"].values():
            if link["entity_id"] in fact_entities | named:
                selected_images.add(link["image_id"])
                for did in link["evidence"]:
                    ev = graph["decision"][did]["mention"]["evidence"]
                    cite(ev["source_turn_id"], {"kind": "image_alignment", "id": link["id"]})
        for iid in selected_images:
            cite(graph["image"][iid]["turn_id"], {"kind": "image", "id": iid})
        # Retrieve only evidence turns from facts/images. Episodes seed QGPP but
        # never inject their own generated descriptions or extra turns into QA.
        background, expanded_provenance = provenance_context(self.store, provenance, current, graph)
        available_turns = {s["turn_id"] for s in background}
        selected_images = {iid for iid in selected_images if graph["image"][iid]["turn_id"] in available_turns}
        retrieved_images = [{k: graph["image"][iid][k] for k in ("id", "key", "path", "turn_id", "role")}
                            for iid in sorted(selected_images)]
        # ECHO runs after the factual branch: its background turns are chosen among the turns that
        # branch did not already retrieve, so its limit is not spent on repeats.
        echo = None
        if answering and self.settings.echo_enabled:
            echo = self.echo.search(self.store, graph, match, current,
                                    background_query=plan["background_query"],
                                    exclude_turns=available_turns)
        route = "both" if echo and echo["status"] == "ok" else "fact"
        if echo and echo["status"] == "ok":
            # Community nodes reach the Reader only as the original turns they stand for.
            echo["background"], echo["images"] = echo_context(
                self.store, [t["turn_id"] for t in echo["turns"]], current, graph)
        trace = {"id": current["id"], "query": current["user"], "plan": plan,
                 "time_focus": plan.get("time_focus"), "fact_k": ppr.get("k", len(facts)),
                 "hypergraph_repair": hypergraph_repair,
                 "speakers": dict(current.get("speakers", {})),
                 "requested_route": "both", "executed_route": route, "echo_called": route != "fact",
                 "echo_attempted": echo is not None, "factual_query": current["user"],
                 "fact_relevance_texts": relevance_texts,
                 "revision": self.store.revision, "match": match,
                 "facts": [{k: v for k, v in f.items() if k != "vector"} for f in facts],
                 "ppr_iterations": ppr["iterations"], "ppr_mass": ppr["mass"],
                 "background": background, "visual_hits": visual_hits, "provenance": provenance,
                 "expanded_provenance": expanded_provenance, "visual_retrieval": visual_trace,
                 "retrieval_version": RETRIEVAL_VERSION,
                 "retrieved_images": retrieved_images,
                 "retrieved_image_views": [image_view(graph["image"][a["id"]]) for a in retrieved_images],
                 "pending_turn_ids": [p["id"] for p in pending], "pending_image_views": pending_views,
                 "current_image_views": current_views, "planner_input": planner_input,
                 "planner_seconds": round(planning_seconds, 4), "planner_attempts": planner_attempts,
                 "local_seconds": round(time.perf_counter() - start - planning_seconds, 4),
                 "faiss": {k: dict(v.stats) for k, v in
                           (("entities", self.entity_index), ("episodes", self.episode_index),
                            ("visual", self.visual_index), ("sending_context", self.sending_index))},
                 "seconds": round(time.perf_counter() - start, 3)}
        if echo is not None:
            trace["echo"] = echo
        return trace

