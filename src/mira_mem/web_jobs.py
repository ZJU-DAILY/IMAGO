"""Resident console service: models stay on one GPU; replay/QA jobs run through the memory pipeline.

`python -m mira_mem.web_jobs ROOT HOME` serves every console memory under HOME. It loads Long-CLIP, SAM3
and ECHO once. The job thread runs queued jobs (job.json files written by web_memory.start_job) one at a
time and keeps each memory's session (store, API clients, retrieval and ECHO indexes) open between
questions. Answered turns join the memory's open topic cache exactly as in replay; when a cache closes
(topic shift, capacity, session boundary) the update thread commits it, so questions never wait for
extraction. Until committed, those turns stay pending and reach the Reader as raw dialogue.
"""
import contextlib
import datetime as dt
import fcntl
import json
import os
import queue
import sys
import threading
import time
import uuid
from dataclasses import replace
from pathlib import Path
from .web_memory import Repository, dump, read_json, stamp
from .sessions import backend_session_id, save_job_snapshot
from .model_registry import resolve, resolve_for_memory


def turn_view(snippet, graph, cached_images=()):
    """An original interaction as shown in the console (captions are display metadata, not Reader input)."""
    cached = {image["id"] for image in cached_images}
    views = {image["id"]: image for image in snippet.get("images", [])}
    return {"id": snippet["turn_id"], "date": snippet["date"], "session_id": snippet.get("session_id"),
            "ordinal": snippet["ordinal"],
            "messages": [{"role": m["role"], "speaker": m.get("speaker") or m["role"].title(), "text": m["text"]}
                         for m in snippet["messages"]],
            "images": [{"id": a["id"], "role": a["role"], "stored": a["id"] in graph["image"] or a["id"] in cached,
                        "caption": graph["image"].get(a["id"], views.get(a["id"], {})).get("caption", "")}
                       for a in snippet.get("attachments", [])]}



def query_transformation(plan):
    """Public query descriptions from the executed plan, never matched memory episodes."""
    if not isinstance(plan, dict):
        return None
    vertices = plan.get("vertices")
    labels = {vertex["id"]: vertex["text"] for vertex in vertices
              if isinstance(vertex, dict) and isinstance(vertex.get("id"), str)
              and isinstance(vertex.get("text"), str) and vertex["text"].strip()} if isinstance(vertices, list) else {}
    episodes = []
    edges = plan.get("hyperedges")
    for edge in edges if isinstance(edges, list) else []:
        if (not isinstance(edge, dict) or not isinstance(edge.get("id"), str) or not edge["id"]
                or not isinstance(edge.get("text"), str) or not edge["text"].strip()):
            continue
        refs = edge.get("vertices")
        entities = list(dict.fromkeys(labels[ref] for ref in refs if isinstance(ref, str) and ref in labels)) if isinstance(refs, list) else []
        episodes.append({"id": edge["id"], "text": edge["text"], "entities": entities})
    background_query = plan.get("background_query")
    if not isinstance(background_query, str) or not background_query.strip():
        background_query = None
    if not episodes and background_query is None:
        return None
    return {"episodes": episodes, "background_query": background_query}


def evidence(trace, graph, *, topology=None):
    """What each retrieval branch returned for one question, for the Evidence and Pipeline panels."""
    from .context import factual_source_blocks
    reasons = trace["expanded_provenance"]
    session_id = trace.get("query_session_id")
    cached_factual_turns = {s["turn_id"] for s in trace["background"]
                           if session_id and s.get("session_id") == session_id}
    cached_factual_images = [image for image in trace.get("session_cache_images", [])
                            if image.get("turn_id") in cached_factual_turns]
    factual = {"turns": [{**turn_view(s, graph, cached_factual_images), "reasons": reasons.get(s["turn_id"], [])} for s in trace["background"]],
               "facts": [{"id": f["id"], "text": f["text"], "turn_ids": sorted({ev["source_turn_id"] for ev in f["evidence"]}),
                          "revised": f["id"] in {c.get("fact_id") for c in trace.get("confirmed_corrections", [])}}
                         for f in trace["facts"]],
               "images": [{"image_id": h["image_id"], "turn_id": h.get("origin_turn"), "score": round(h["score"], 4)}
                          for h in trace["visual_hits"]],
               "retrieved_images": list(dict.fromkeys(a["id"] for a in trace["retrieved_images"] + cached_factual_images))}
    used = set(trace.get("used_factual_ids", [])) & set(trace.get("presented_factual_ids", []))
    factual["blocks"] = [{**block, "used": block["id"] in used}
                         for block in factual_source_blocks(trace["background"])]
    factual["used_ids"] = [block["id"] for block in factual["blocks"] if block["used"]]
    echo, background = trace.get("echo"), None
    if echo:
        background = {k: echo.get(k) for k in ("status", "model", "seconds", "seeds", "visual_seeds")}
        if echo["status"] == "ok":
            from .community_evidence import community_edges
            members = {n["id"] for n in echo["community"] if n["kind"] == "entity"}
            background.update(
                nodes=echo["community"], turns=len(echo["turns"]),
                edges=community_edges(graph, echo["community"], topology=topology,
                                      recorded_associations=echo.get("association_edges", [])),
                crops={eid: [{"image_id": a["image_id"], "crop_id": a["crop_id"]} for a in links][:1]
                       for eid, links in group_alignments(graph, members).items()})
    result = {"requested_route": trace["requested_route"], "executed_route": trace["executed_route"],
            "need": trace["plan"].get("need"),
            "echo_called": trace["echo_called"], "factual": factual, "background": background,
            "timing": {"planner": trace["planner_seconds"], "retrieval": trace["local_seconds"],
                       "echo": (echo or {}).get("seconds"), "total": trace["seconds"]}}
    transformed = query_transformation(trace.get("plan"))
    if transformed is not None:
        result["query_transformation"] = transformed
    cache = trace.get("interaction_cache") or {}
    if session_id and cache.get("session_id") == session_id:
        snippets = [s for s in cache.get("turns", []) if s.get("session_id") == session_id]
        ids = {s["turn_id"] for s in snippets}
        images = [image for image in cache.get("images", []) if image.get("turn_id") in ids]
        if snippets:
            result["interaction_cache"] = {"session_id": session_id,
                "turns": [turn_view(s, graph, images) for s in snippets],
                "images": [image["id"] for image in images]}
    return result


def group_alignments(graph, entities):
    out = {}
    for link in graph["alignment"].values():
        if link["entity_id"] in entities:
            out.setdefault(link["entity_id"], []).append(link)
    return out


class Shared:
    """A GPU model used by the job and update threads: one call at a time. Long-CLIP caches vectors in the
    store this handle is bound to, i.e. the calling thread's own connection to its memory."""

    def __init__(self, model, lock, store=None):
        self._model, self._lock, self.store = model, lock, store

    def __getattr__(self, name):
        return getattr(self._model, name)

    def _call(self, name, *args):
        with self._lock:
            if hasattr(self._model, "store"):
                self._model.store = self.store
            return getattr(self._model, name)(*args)

    def text(self, texts):
        return self._call("text", texts)

    def image(self, paths):
        return self._call("image", paths)

    def ground(self, image_path, concept):
        return self._call("ground", image_path, concept)


class Models:
    """GPU models shared by every memory: loaded once when the service starts."""

    def __init__(self, root):
        from .config import Settings, select_gpu
        self.root, self.gpu = Path(root), select_gpu()
        import torch
        torch.set_num_threads(4)
        from .embedding import LongCLIP
        from echo import DEFAULT_MODEL
        from echo.runtime import EchoBackground
        self.lock = threading.RLock()
        self.clip = LongCLIP(self.root / "models/LongCLIP-B/longclip-B.pt", None)
        self.echo = EchoBackground(self.root / DEFAULT_MODEL, self.clip)
        self._sam = {}
        self.sam(Settings())

    def sam(self, settings):
        """SAM3 fixes its score threshold when loaded; keep one per threshold in use."""
        with self.lock:
            if settings.sam_score not in self._sam:
                from .vision import SAM3
                self._sam[settings.sam_score] = SAM3(self.root / "models/SAM3/sam3.pt", settings)
            return self._sam[settings.sam_score]


class Session:
    """One memory opened by one thread (SQLite connections belong to their thread)."""

    def __init__(self, repo, identifier, models, echo):
        from .config import Settings
        from .store import Store
        from .llm import Gateway
        from .text_embedding import TextEmbedding, SplitEmbedding
        from .migration import check_text_space
        from .vision import ImageManager
        from .retrieval import Retriever
        from .pipeline import MemorySystem
        directory = repo.directory(identifier)
        import sqlite3
        with contextlib.closing(sqlite3.connect(directory / "memory.sqlite3")) as db:
            scenario = json.loads(db.execute("SELECT data FROM metadata WHERE key='scenario'").fetchone()[0])
        self.store = store = Store(directory, scenario)
        store.db.execute("PRAGMA busy_timeout=60000")   # the other thread may be committing
        settings = Settings(**store.meta("settings", {}))
        store.set_meta("settings", settings.to_dict())
        # QA always uses factual retrieval plus ECHO; replay and commits (construction) never run ECHO.
        settings = replace(settings, echo_enabled=echo)
        self.scenario, self.settings = scenario, settings
        self.root, self.directory, self.gateways = repo.root, directory, {}
        # The text-embedding space always comes from llm.json; only the chat model is selectable.
        config = repo.root / "llm.json"
        gateway = self._gateway(resolve_for_memory(repo.root, directory))
        self.encoder = TextEmbedding(config, store, settings.text_embedding_model, settings.text_embedding_dim)
        check_text_space(store, self.encoder)
        clip = Shared(models.clip, models.lock, store)
        emb = SplitEmbedding(self.encoder, clip)
        images = ImageManager(store, gateway, emb, Shared(models.sam(settings), models.lock), settings)
        for descriptor in store.all("image"):
            store.put("image_cache", descriptor["id"], descriptor)
        self.warm_failed = None
        background = None
        if echo:
            background = models.echo.bind(clip)
            background.max_turns = settings.echo_max_turns
        retriever = Retriever(store, gateway, emb, images, settings, background)
        self.images = images
        self.memory = MemorySystem(store, gateway, emb, images, retriever, settings)

    def _gateway(self, config):
        """One gateway per model configuration; an edited model file gets a fresh one."""
        from .llm import Gateway
        cached = self.gateways.get(config["id"])
        if cached and cached[0] == config:
            return cached[1]
        if cached:
            with contextlib.suppress(Exception):
                cached[1].client.close()
        gateway = Gateway(config, self.store, self.settings.enable_thinking)
        self.gateways[config["id"]] = (config, gateway)
        return gateway

    def use_model(self, model_id=None):
        """Planner, reader, image descriptions and extraction of this memory use the given chat model,
        or the memory's own when none is named. Returns the model ID in use."""
        config = resolve(self.root, model_id) if model_id else resolve_for_memory(self.root, self.directory)
        gateway = self._gateway(config)
        self.memory.gateway = self.memory.retriever.gateway = self.images.gateway = gateway
        return config["id"]

    def warm(self):
        """Bring retrieval views up to the store's revision before the next question needs them.

        After a background commit the next question would otherwise rebuild the graph delta, matcher,
        PPR table and ECHO index itself. Returns True when anything was rebuilt.
        """
        retriever, revision = self.memory.retriever, self.store.revision
        if (retriever._graph is not None and retriever._revision == revision) or self.warm_failed == revision:
            return False
        try:
            graph = retriever.graph()
            retriever.fact_table(graph)
            if retriever.echo is not None:
                retriever.echo.index(self.store, graph)
        except Exception:
            self.warm_failed = revision          # retried at the next revision or by the next question
            raise
        return True

    def close(self):
        with contextlib.suppress(Exception):
            self.encoder.client.close()
        for _, gateway in self.gateways.values():
            with contextlib.suppress(Exception):
                gateway.client.close()
        with contextlib.suppress(Exception):
            self.store.db.close()


class MemoryLocks:
    """Each memory's writer lock, held by this service while its job or update thread works on it.
    Editors and exports in other processes wait; the two threads share it instead of excluding each other."""

    def __init__(self, repo):
        self.repo, self.guard, self.held = repo, threading.Lock(), {}

    @contextlib.contextmanager
    def hold(self, identifier):
        while True:
            with self.guard:
                entry = self.held.get(identifier)
                if entry:
                    entry[1] += 1
                    break
                handle = (self.repo.directory(identifier) / "writer.lock").open("a")
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    handle.close()
                else:
                    self.held[identifier] = [handle, 1]
                    break
            time.sleep(0.2)                     # an edit or export is in progress
        try:
            yield
        finally:
            with self.guard:
                entry = self.held[identifier]
                entry[1] -= 1
                if not entry[1]:
                    fcntl.flock(entry[0], fcntl.LOCK_UN)
                    entry[0].close()
                    del self.held[identifier]


class Updater(threading.Thread):
    """Commits closed topic caches in order, in the background. update.json records them per memory."""

    def __init__(self, repo, models, locks):
        super().__init__(daemon=True)
        self.repo, self.models, self.locks = repo, models, locks
        self.queue, self.sessions, self.guard, self.taken = queue.Queue(), {}, threading.Lock(), {}

    def committing(self, identifier):
        with self.guard:
            return set(self.taken.get(identifier, ()))

    def submit(self, identifier, turn_ids, reason, batch=None):
        batch = batch or {"id": uuid.uuid4().hex, "turn_ids": list(turn_ids), "reason": reason,
                          "status": "queued", "queued_at": stamp()}
        with self.guard:
            self.taken.setdefault(identifier, set()).update(batch["turn_ids"])
        self.record(identifier, batch)
        self.queue.put((identifier, batch))

    def record(self, identifier, batch, **values):
        with self.guard:
            path = self.repo.directory(identifier) / "update.json"
            state = read_json(path) if path.is_file() else {"batches": []}
            batch.update(values)
            state["batches"] = [b for b in state["batches"] if b["id"] != batch["id"]][-19:] + [batch]
            dump(path, state)

    def resume(self):
        """Batches an earlier service accepted but did not finish (commits are idempotent per cache)."""
        for path in self.repo.home.glob("*/update.json"):
            try:
                for batch in read_json(path)["batches"]:
                    if batch["status"] in ("queued", "running"):
                        self.submit(path.parent.name, batch["turn_ids"], batch["reason"], {**batch, "status": "queued"})
            except (OSError, ValueError, KeyError) as error:
                print(f"cannot resume updates of {path.parent.name}: {error}", flush=True)

    def release_removed(self):
        """Close this thread's memories whose working copy a newer demo import removed."""
        for identifier in [key for key in self.sessions if not (self.repo.home / key).exists()]:
            self.sessions.pop(identifier).close()

    def run(self):
        while True:
            try:
                identifier, batch = self.queue.get(timeout=5)
            except queue.Empty:
                self.release_removed()
                continue
            try:
                if not (self.repo.home / identifier).exists():
                    continue                    # the working copy was removed; its pending turns went with it
                self.record(identifier, batch, status="running", started_at=stamp())
                with self.locks.hold(identifier):
                    if identifier not in self.sessions:
                        self.sessions[identifier] = Session(self.repo, identifier, self.models, echo=False)
                    store = self.sessions[identifier].store
                    self.sessions[identifier].use_model()   # background commits follow the memory's model
                    pending = set(store.meta("pending", []))
                    turns = [store.get("turn", tid) for tid in batch["turn_ids"] if tid in pending]
                    if turns:
                        self.sessions[identifier].memory.flush(batch["reason"], turns)
                    self.record(identifier, batch, status="done", revision=store.revision, finished_at=stamp())
            except Exception as error:
                # The turns stay pending and rejoin the open cache, so a later cache commits them.
                with contextlib.suppress(OSError, ValueError):
                    self.record(identifier, batch, status="failed", error=str(error)[:1000], finished_at=stamp())
                session = self.sessions.pop(identifier, None)
                if session:
                    session.close()
            finally:
                with self.guard:
                    self.taken.get(identifier, set()).difference_update(batch["turn_ids"])


def ask(job, session, updater, identifier, progress):
    memory, store, scenario = session.memory, session.store, session.scenario
    closed = []

    def commit(turn_ids, reason):
        closed.append(reason)
        updater.submit(identifier, turn_ids, reason)

    memory.committer = commit
    memory.committing = lambda: updater.committing(identifier)
    previous = store.all("turn")
    tid = "chat_" + uuid.uuid4().hex
    speakers = previous[-1].get("speakers") if previous else None
    current = {"id": tid, "key": scenario + "::" + tid, "scenario": scenario,
               "session_id": backend_session_id(job.get("session_id")), "date": dt.date.fromisoformat(job["date"]).isoformat(),
               "date_precision": "day", "ordinal": max((t["ordinal"] for t in previous), default=-1) + 1,
               "user": job["question"], "source_file": None,
               "user_images": [{"id": image["id"], "key": scenario + "::" + image["id"], "path": image["path"],
                                "turn_id": tid, "role": "user"} for image in job.get("images", [])],
               "speakers": speakers or {"user": "User", "assistant": "Assistant"}}
    progress(phase="Routing the query and retrieving memory", stage="retrieval", turn_id=tid)
    graph = memory.retriever.graph()
    trace = memory.prepare(current, answering=True)
    topology = None
    if (trace.get("echo") or {}).get("status") == "ok":
        from .community_evidence import build_topology
        if trace.get("revision") != store.revision:
            raise ValueError("Background evidence and memory have different revisions")
        # run() holds the writer lock through both evidence snapshots and answering.
        # Rebuild display membership even for prepared traces predating that field.
        topology = build_topology(graph, store.all("turn"), store.all("commit"))
    found = evidence(trace, graph, topology=topology)
    progress(phase="Generating the answer", stage="answer", result={"evidence": found})
    started = time.perf_counter()
    preview, last_write = [], [0.0]

    def on_delta(text):
        preview.append(text)
        now = time.perf_counter()
        if now - last_write[0] >= 0.1:
            last_write[0] = now
            partial = "".join(preview)
            progress(answer_partial=partial, result={"evidence": found,
                     "answer_images": answer_images(partial, trace, current)})

    answer, trace = memory.answer(current, persist=True, conversational=True,
                                  evidence_reporting=True, on_delta=on_delta)   # reuses the prepared retrieval
    found = evidence(trace, graph, topology=topology)
    found["timing"]["reader"] = round(time.perf_counter() - started, 3)
    # The turn joined the open topic cache; a cache it closed is committed by the update thread.
    taken = updater.committing(identifier)
    update = {"committing": closed, "open_cache": sum(t not in taken for t in store.meta("pending", []))}
    progress(result={"answer": answer, "reader_output": trace["reader_output"], "evidence": found, "update": update,
                     "answer_images": answer_images(answer, trace, current)}, answer_partial="")


def answer_images(answer, trace, current):
    """Remembered images the answer names by ID, attached to the reply; the question's own uploads are not."""
    from .answers import cited_image_ids
    from .context import referenced_images
    uploads = {image["id"] for image in current["user_images"]}
    shown = {iid: tid for iid, tid in referenced_images(trace["qa_parts"]).items() if iid not in uploads}
    return [{"id": iid, "turn_id": shown[iid]} for iid in cited_image_ids(answer, list(shown))]


def run(repo, job, models, sessions, updater, locks):
    identifier = job["memory_id"]
    directory = repo.directory(identifier)

    def progress(**values):
        job.update(values, updated_at=stamp())
        dump(directory / "job.json", job)

    try:
        with locks.hold(identifier):
            progress(status="running", phase="Opening memory", gpu=models.gpu["physical_index"])
            if job["action"] == "replay":
                stale = sessions.pop(identifier, None)
                if stale:
                    stale.close()
                session = Session(repo, identifier, models, echo=False)
                try:
                    session.use_model()
                    turns = read_json(directory / "turns.json")
                    store = session.store
                    progress(phase="Replaying chat history", total=len(turns), completed=len(store.all("turn")))

                    def on_turn(event):
                        completed = len(store.all("turn"))
                        progress(completed=completed, revision=event["revision"],
                                 phase="Extracting and committing final memories" if completed == len(turns) else "Replaying chat history")

                    session.memory.replay(turns, progress=on_turn)
                    progress(completed=len(turns), revision=store.revision)
                finally:
                    session.close()
            else:
                if identifier not in sessions:
                    sessions[identifier] = Session(repo, identifier, models, echo=True)
                progress(model=sessions[identifier].use_model(job.get("model")))
                ask(job, sessions[identifier], updater, identifier, progress)
            repo.update_info(identifier, status="ready")
            progress(status="completed", phase="Complete", finished_at=stamp())
            if job["action"] == "ask" and job.get("turn_id"):
                save_job_snapshot(directory, job)
    except Exception as error:
        # Gateway errors redact credentials; never return prompts or worker logs.
        progress(status="failed", phase="Job failed", error=str(error)[:1000], finished_at=stamp())
        repo.update_info(identifier, status="failed" if job["action"] == "replay" else "ready")
        stale = sessions.pop(identifier, None)
        if stale:
            stale.close()


def queued(repo):
    jobs = []
    for path in repo.home.glob("*/job.json"):
        try:
            job = read_json(path)
        except (OSError, ValueError):
            continue
        if job.get("status") == "queued":
            jobs.append(job)
    return sorted(jobs, key=lambda job: job["started_at"])


def serve(root, home):
    repo = Repository(root, home)
    lock = (repo.home / "service.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return                                  # another service already owns the GPU models
    state = {"pid": os.getpid(), "status": "loading", "started_at": stamp()}
    dump(repo.home / "service.json", state)
    try:
        models = Models(root)
    except Exception as error:
        dump(repo.home / "service.json", {**state, "status": "failed", "error": str(error)[:1000]})
        raise
    locks = MemoryLocks(repo)
    updater = Updater(repo, models, locks)
    updater.start()
    updater.resume()
    dump(repo.home / "service.json", {**state, "status": "ready", "gpu": models.gpu["physical_index"], "ready_at": stamp()})
    sessions = {}
    def open_for_chat(identifier):
        if identifier not in sessions:
            with locks.hold(identifier):
                sessions[identifier] = Session(repo, identifier, models, echo=True)
    while True:
        from .web_prepare import prepare_pending
        from .search import process_search_requests
        for identifier in [key for key in sessions if not (repo.home / key).exists()]:
            sessions.pop(identifier).close()   # replaced by a newer demo import
        prepare_pending(repo, open_for_chat)
        try:
            process_search_requests(repo, models)
        except Exception as error:
            print(f"search request failed outside its handler: {error}", flush=True)
        jobs = queued(repo)
        for job in jobs:
            try:
                run(repo, job, models, sessions, updater, locks)
            except Exception as error:          # a broken job must not stop the service
                print(f"job {job['id']} failed outside its handler: {error}", flush=True)
        if not jobs:
            # Idle: rebuild retrieval views that a background commit made stale (one memory per pass).
            # Read-only work on this thread's own sessions, so no writer lock is taken.
            for identifier, session in list(sessions.items()):
                try:
                    if session.warm():
                        break
                except Exception as error:
                    print(f"warming {identifier} failed: {error}", flush=True)
        time.sleep(0.3)


if __name__ == "__main__":
    serve(*sys.argv[1:3])
