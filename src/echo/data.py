"""Training data for ECHO: synthetic memory queries labelled by an LLM, and their HSGM seeds.

label: questions the user could ask weeks later about short windows of past turns (and about pairs of
       sessions that mention the same entity), written and labelled by the LLM in one call: seed / core /
       context entities among the candidates (the window's entities + their top fact neighbours).
       Benchmark QAs are never used.
seeds: each question is posed to MIRA's own planner on a scratch copy of the finished memory, exactly as an
       evaluation query; HSGM matches the query hypergraph, and the data vertices matched in every
       hypothesis (vertex_map) are kept. The built memory is never written.
Rows refer to entities by record id.
"""
import collections
import hashlib
import json
import random
import re
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import httpx

LABEL_RULES = """Label definitions (use only candidate ids such as "E12"):
- seed: the 1-2 entities the question is centrally about, i.e. the entity explicitly named or unambiguously referred to (a dog's name, an object, a place). Seeds must also appear in core.
- core: entities whose stored facts are needed to answer the question (the evidence).
- context: other entities that give useful related background for understanding the question or its answer, but are not strictly needed.
- Do not list irrelevant entities. Prefer specific entities over generic words. The persona marked (persona) is context only when the question is not about them; it is core when the question asks about the persona's own actions, feelings or plans."""

SYNTH_SYSTEM = ("You create evaluation data for a long-term conversational memory. Given a short window of past "
                "dialogue turns and the memory entities extracted from them, write questions that the user could "
                "ask the assistant much later, and mark which entities are relevant to each. Return one JSON object only.")


class LLM:
    """Thread-safe chat client for an llm.json endpoint with a resumable JSONL response cache."""

    def __init__(self, config_path, cache_path, thinking=False):
        cfg = json.loads(Path(config_path).read_text(encoding="utf-8-sig"))
        self.model, self._key = cfg["model"].strip(), cfg["api-key"].strip()
        parts = urlsplit(cfg["base-url"].strip().rstrip("/"))
        path = parts.path.rstrip("/") or "/v1"
        if not path.endswith("/chat/completions"):
            path += "/chat/completions"
        self.url = urlunsplit((parts.scheme, parts.netloc, path, parts.query, ""))
        self.thinking = thinking
        self.cache_path = Path(cache_path)
        self.lock = threading.Lock()
        self.cache = {}
        if self.cache_path.exists():
            for line in self.cache_path.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    self.cache[row["key"]] = row
        self.usage = {"calls": 0, "cached": 0, "prompt_tokens": 0, "completion_tokens": 0, "errors": 0}
        self.local = threading.local()

    def _client(self):
        if not hasattr(self.local, "client"):
            self.local.client = httpx.Client(timeout=httpx.Timeout(180, connect=20))
        return self.local.client

    def key(self, system, prompt, tag):
        return hashlib.sha256(json.dumps([self.model, tag, system, prompt, self.thinking]).encode()).hexdigest()[:32]

    def complete(self, system, prompt, tag, json_mode=True, retries=4):
        key = self.key(system, prompt, tag)
        with self.lock:
            hit = self.cache.get(key)
        if hit is not None:
            self.usage["cached"] += 1
            return hit["text"]
        payload = {"model": self.model, "stream": False, "temperature": 0.0,
                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]}
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if self.model.lower().startswith("qwen"):
            payload["enable_thinking"] = self.thinking
        last = None
        for attempt in range(retries):
            try:
                t0 = time.perf_counter()
                r = self._client().post(self.url, headers={"Authorization": "Bearer " + self._key}, json=payload)
                if r.status_code in (429, 500, 502, 503, 504):
                    last = f"HTTP {r.status_code}"
                    time.sleep(2 ** attempt * 2)
                    continue
                if r.status_code != 200:
                    raise RuntimeError(f"HTTP {r.status_code}: " + r.text[:300].replace(self._key, "[REDACTED]"))
                data = r.json()
                text = data["choices"][0]["message"].get("content") or ""
                finish = data["choices"][0].get("finish_reason")
                usage = data.get("usage", {})
                row = {"key": key, "tag": tag, "text": text, "finish": finish, "usage": usage,
                       "seconds": round(time.perf_counter() - t0, 2)}
                with self.lock:
                    self.cache[key] = row
                    with self.cache_path.open("a") as fh:
                        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    self.usage["calls"] += 1
                    self.usage["prompt_tokens"] += usage.get("prompt_tokens", 0)
                    self.usage["completion_tokens"] += usage.get("completion_tokens", 0)
                if finish == "length":
                    raise RuntimeError("truncated response")
                return text
            except (httpx.RequestError, json.JSONDecodeError) as exc:
                last = repr(exc)
                time.sleep(2 ** attempt * 2)
        with self.lock:
            self.usage["errors"] += 1
        raise RuntimeError(f"LLM call failed after {retries} attempts: {last}")


def parse_json(text):
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start:end + 1])
        raise


# ------------------------------------------------------------------------------------- labelling
def turn_entities(g):
    out = collections.defaultdict(set)
    for f in g.facts:
        for t in f["turns"]:
            out[t].update([f["s"], f["o"]])
    return out


def fact_adjacency(g):
    adj = collections.defaultdict(set)
    for u, v in g.edges:
        adj[u].add(v)
        adj[v].add(u)
    return adj


def turn_text(g, tid):
    t = g.turns.get(tid)
    if not t:
        return f"[{tid}] (turn not in memory)"
    names = t.get("speakers") or {}
    lines = [f"[{tid} | {t.get('date')}]",
             f"User ({names.get('user', 'user')}): {t.get('user', '').strip()}",
             f"Assistant: {t.get('assistant', '').strip()}"]
    for im in g.turn_images.get(tid, []):
        lines.append(f"(image {im['id']} sent by {im.get('role') or 'user'}: {im.get('caption', '').strip()})")
    return "\n".join(lines)


def neighbours(adj, base, hub, limit):
    score = collections.Counter()
    for u in base:
        if u == hub:
            continue
        for v in adj[u]:
            if v not in base and v != hub:
                score[v] += 1
    return [v for v, _ in sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]]


def candidate_block(g, cands, turns_focus, max_facts=3):
    lines, focus = [], set(turns_focus)
    for k, e in enumerate(cands):
        ent = g.entities[e]
        ranked = sorted(g.ent_facts[e], key=lambda f: (0 if set(g.facts[f]["turns"]) & focus else 1, f))[:max_facts]
        ftxt = "; ".join(g.facts[f]["text"] for f in ranked)
        alias = f" (aliases: {', '.join(ent['aliases'][:3])})" if ent.get("aliases") else ""
        tag = " (persona)" if e == g.hub else ""
        lines.append(f"E{k}: {ent['name']}{tag}{alias} | facts: {ftxt}")
    return "\n".join(lines)


def validate(obj, n_cands, need_question=False):
    def ids(key):
        out = []
        for x in obj.get(key, []) or []:
            s = str(x).strip().upper()
            if s.startswith("E") and s[1:].isdigit() and int(s[1:]) < n_cands:
                out.append(int(s[1:]))
            else:
                raise ValueError(f"bad id {x!r} in {key}")
        return out
    seed, core, ctx = ids("seed"), ids("core"), ids("context")
    if not core:
        raise ValueError("empty core")
    if not seed:
        raise ValueError("empty seed")
    core = list(dict.fromkeys(core + [s for s in seed if s not in core]))
    ctx = [c for c in dict.fromkeys(ctx) if c not in core]
    if need_question and not str(obj.get("question", "")).strip():
        raise ValueError("empty question")
    return seed, core, ctx


def ask(llm, system, prompt, tag, check):
    last = None
    for attempt in range(3):
        p = prompt if attempt == 0 else prompt + f"\n\nYour previous output was invalid ({last}). Follow the format exactly."
        try:
            text = llm.complete(system, p, tag + (f"-r{attempt}" if attempt else ""))
            return check(parse_json(text))
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            last = str(exc)[:200]
    raise ValueError(last)


def synth_items(graphs, window=3, stride=2, max_neigh=25, cross_per_scenario=20, seed=13):
    """Turn windows of each session, plus cross-session pairs around one entity; `graphs` by scenario."""
    rng = random.Random(seed)
    items = []
    for name in sorted(graphs):
        g = graphs[name]
        adj, hub, by_turn = fact_adjacency(g), g.hub, turn_entities(g)
        sessions = collections.defaultdict(list)
        for tid, t in g.turns.items():
            sessions[t.get("session_id")].append((t["ordinal"], tid))
        for rows in sessions.values():
            tids = [tid for _, tid in sorted(rows)]
            for start in range(0, max(1, len(tids) - window + 1), stride):
                win = tids[start:start + window]
                base = sorted({e for t in win for e in by_turn.get(t, [])})
                if len(base) < 2:
                    continue
                cands = base + neighbours(adj, set(base), hub, max_neigh)
                items.append({"scenario": name, "kind": "window", "turns": win, "candidates": cands})
        # cross-session windows: one entity (not the persona) evidenced in >= 2 sessions
        ent_sessions = collections.defaultdict(lambda: collections.defaultdict(set))
        for f in g.facts:
            for t in f["turns"]:
                sess = g.turns.get(t, {}).get("session_id")
                if sess:
                    for e in (f["s"], f["o"]):
                        if e != hub:
                            ent_sessions[e][sess].add(t)
        multi = [e for e, ss in ent_sessions.items() if len(ss) >= 2]
        rng.shuffle(multi)
        for e in multi[:cross_per_scenario]:
            ss = sorted(ent_sessions[e].items(), key=lambda kv: min(g.turns[t]["ordinal"] for t in kv[1]))
            picks = [ss[0], ss[-1]] if len(ss) > 1 else ss
            win = sorted({min(ts, key=lambda t: g.turns[t]["ordinal"]) for _, ts in picks},
                         key=lambda t: g.turns[t]["ordinal"])
            base = sorted({x for t in win for x in by_turn.get(t, [])})
            if len(base) < 2 or len(win) < 2:
                continue
            cands = base + neighbours(adj, set(base), hub, max_neigh)
            items.append({"scenario": name, "kind": "cross_session", "focus": e, "turns": win, "candidates": cands})
    return items


def synth_prompt(g, it, n_questions):
    turns = "\n\n".join(turn_text(g, t) for t in it["turns"])
    focus = ""
    if it["kind"] == "cross_session":
        focus = (f"\nThese turns come from different sessions and all mention "
                 f"\"{g.entities[it['focus']]['name']}\"; at least one question must connect information "
                 f"from both sessions.")
    return (f"DIALOGUE TURNS:\n{turns}\n{focus}\n\nCANDIDATE ENTITIES (extracted from memory):\n"
            f"{candidate_block(g, it['candidates'], it['turns'])}\n\n"
            f"Write {n_questions} different questions the user might ask the assistant weeks later about these turns. "
            "Vary the type: factual recall, reasoning that combines several details, time/date, the user's "
            "feelings or preferences, or (only if an image was shared) what a shared photo showed. Each question "
            "must be answerable from the turns, must name or clearly refer to at least one specific entity, and "
            "must not copy sentences verbatim.\n\n" + LABEL_RULES +
            '\n\nReturn {"queries": [{"type": "...", "question": "...", "answer": "...", "clue": ["turn ids used"], '
            '"seed": [...], "core": [...], "context": [...]}]}.')


def item_key(it):
    return f"synth|{it['scenario']}|{it['kind']}|{'+'.join(it['turns'])}"


def label(graphs, llm, out_path, workers=8, n_questions=2, scenarios=None, limit=0, **item_args):
    """Write one JSONL row per labelled window (resumable): the window, its candidates and its queries."""
    items = synth_items(graphs, **item_args)
    if scenarios:
        items = [it for it in items if it["scenario"] in scenarios]
    if limit:
        items = items[:limit]
    done = set()
    if out_path.exists():
        done = {json.loads(line)["item_key"] for line in out_path.read_text().splitlines() if line.strip()}
    todo = [it for it in items if item_key(it) not in done]
    print(f"{len(items)} items, {len(done)} already labelled, {len(todo)} to run", flush=True)

    def check(obj, g, it):
        qs = obj.get("queries")
        if not isinstance(qs, list) or not qs:
            raise ValueError("no queries")
        ids = [g.entities[c]["id"] for c in it["candidates"]]
        out = []
        for q in qs[:max(n_questions, 1)]:
            seed, core, ctx = validate(q, len(ids), need_question=True)
            clue = [t for t in (q.get("clue") or []) if t in it["turns"]] or list(it["turns"])
            out.append({"type": str(q.get("type", "")), "question": q["question"].strip(),
                        "answer": str(q.get("answer", "")).strip(), "clue": clue,
                        "seed": [ids[i] for i in seed], "core": [ids[i] for i in core],
                        "context": [ids[i] for i in ctx]})
        return out

    def work(it):
        g = graphs[it["scenario"]]
        labels = ask(llm, SYNTH_SYSTEM, synth_prompt(g, it, n_questions), item_key(it),
                     lambda obj: check(obj, g, it))
        row = {"item_key": item_key(it), **it, "candidates": [g.entities[c]["id"] for c in it["candidates"]],
               "labels": labels}
        if "focus" in it:
            row["focus"] = g.entities[it["focus"]]["id"]
        return row

    lock, failures = threading.Lock(), collections.Counter()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(workers) as pool, out_path.open("a") as fh:
        futures = [pool.submit(work, it) for it in todo]
        for n, fut in enumerate(as_completed(futures), 1):
            try:
                row = fut.result()
                with lock:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fh.flush()
            except Exception as exc:  # noqa: BLE001 - record and continue
                failures[str(exc)[:80]] += 1
            if n % 50 == 0:
                print(f"  {n}/{len(todo)} usage={llm.usage} failures={sum(failures.values())}", flush=True)
    print("failures:", dict(failures.most_common(10)), "usage:", llm.usage, flush=True)


def label_queries(labels_path, scenario=None):
    """Every labelled synthetic query with its key, scenario and the candidates its window showed."""
    out = []
    for line in Path(labels_path).read_text().splitlines():
        r = json.loads(line)
        if scenario is None or r["scenario"] == scenario:
            out += [{**q, "key": f"{r['item_key']}#{j}", "scenario": r["scenario"], "candidates": r["candidates"]}
                    for j, q in enumerate(r["labels"])]
    return out


# ------------------------------------------------------------------------------------------ seeds
def pairs(mapping):
    """vertex_map / episode_map as [query id, data id] pairs (the live matcher returns dicts)."""
    items = mapping.items() if isinstance(mapping, dict) else mapping
    return [[str(a), str(b)] for a, b in items]


def done_keys(out_dir, scenario):
    done = set()
    for path in Path(out_dir).glob(f"{scenario}*.jsonl"):
        for line in path.read_text().splitlines():
            try:
                done.add(json.loads(line)["key"])
            except (json.JSONDecodeError, KeyError):
                pass                          # a line cut by an interrupted run; it is redone
    return done


def plan_seeds(memory_dir, scenario, queries, out_dir, llm_config, clip_checkpoint, scratch, shard=0, num_shards=1):
    """Pose each query to MIRA's planner + HSGM on a scratch copy of the finished memory."""
    from mira_mem.config import Settings
    from mira_mem.context import planner_parts
    from mira_mem.embedding import LongCLIP
    from mira_mem.llm import Gateway
    from mira_mem.migration import check_text_space
    from mira_mem.retrieval import Retriever
    from mira_mem.store import Store
    from mira_mem.text_embedding import SplitEmbedding, TextEmbedding
    from mira_mem.util import stable_id
    from mira_mem.vision import ImageManager

    work = Path(scratch) / f"{scenario}.s{shard}"
    work.mkdir(parents=True, exist_ok=True)
    shutil.copy(Path(memory_dir) / scenario / "memory.sqlite3", work / "memory.sqlite3")
    store = Store(work, scenario)
    if store.pending():
        raise ValueError("The scenario build is not complete (pending turns).")
    settings = Settings(**store.meta("settings"))
    gateway = Gateway(Path(llm_config), store, settings.enable_thinking)
    text_encoder = TextEmbedding(Path(llm_config), store, settings.text_embedding_model, settings.text_embedding_dim)
    clip = LongCLIP(Path(clip_checkpoint), store)
    check_text_space(store, text_encoder)
    emb = SplitEmbedding(text_encoder, clip)
    images = ImageManager(store, gateway, emb, None, settings)
    retriever = Retriever(store, gateway, emb, images, settings)
    graph = retriever.graph()
    turns = sorted(store.all("turn"), key=lambda t: t["ordinal"])
    suffix = "" if num_shards == 1 else f".s{shard}of{num_shards}"
    out_path = Path(out_dir) / f"{scenario}{suffix}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = done_keys(out_dir, scenario)
    todo = [q for i, q in enumerate(queries) if q["key"] not in done and i % num_shards == shard]
    with out_path.open("a") as fh:
        for n, q in enumerate(todo, 1):
            qid = stable_id("echo_seed_v1", scenario, q["key"], q["question"])
            current = {"id": qid, "key": scenario + "::" + qid, "scenario": scenario,
                       "session_id": "evaluation", "date": turns[-1]["date"], "date_precision": "day",
                       "user": q["question"], "user_images": [], "ordinal": len(turns) + n,
                       "source_file": None, "evaluation_query": True}
            if turns[-1].get("speakers"):
                current["speakers"] = dict(turns[-1]["speakers"])
            if q.get("question_image"):
                path = Path(q["question_image"]).resolve()
                current["user_images"].append({"id": path.stem, "key": scenario + "::" + path.stem,
                                               "path": str(path), "turn_id": qid, "role": "user",
                                               "attachment_origin": "evaluation_query"})
            row = {"key": q["key"], "scenario": scenario, "source": "synth"}
            try:
                for attachment in current["user_images"]:
                    images.ensure_query(attachment)
                views = images.visible([a["id"] for a in current["user_images"]])
                plan, attempts = retriever._plan(current, planner_parts(current, [], views))
                match = retriever.matcher.match(plan, emb, settings)
                hyps = sorted(match["matches"], key=lambda m: -m["weight"])
                row.update({"status": "ok", "planner_attempts": attempts,
                            "plan": {k: plan.get(k) for k in ("query", "background_query", "route", "vertices", "hyperedges")},
                            "hypotheses": [{"weight": m["weight"], "score": m["score"],
                                            "vertex_map": pairs(m["vertex_map"]),
                                            "episode_map": pairs(m["episode_map"])} for m in hyps],
                            "seeds": sorted({e for _, e in pairs(hyps[0]["vertex_map"])}) if hyps else []})
            except Exception as exc:  # noqa: BLE001 - record and continue
                row.update({"status": "error", "error": f"{type(exc).__name__}: {exc}"[:300]})
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            if n % 25 == 0:
                print(f"{scenario}: {n}/{len(todo)}", flush=True)
    store.db.close()
    shutil.rmtree(work)                       # the scratch copy is disposable
    print(f"{scenario}: done {len(todo)} queries", flush=True)


def read_seeds(seed_dir):
    """key -> hypotheses (lists of matched entity ids, best first) from every seeds JSONL file."""
    out = {}
    for path in sorted(Path(seed_dir).glob("*.jsonl")):
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if r.get("status") == "ok":
                out[r["key"]] = [[e for _, e in h["vertex_map"]] for h in r["hypotheses"]]
    return out
