"""Resident console service of one baseline method: python -m baselines.web_jobs METHOD ROOT HOME, run in the
method's own environment (.venvs/METHOD, or .venv for Omni-SimpleMem).

It starts the local services the method needs (baselines.services), keeps each memory open between questions and runs
the queued jobs (job.json files written by baselines.web_memory.start_job) one at a time: answering a question, or
ingesting an imported chat history. The method's adapter (baselines.<method>.Memory) runs the method's own question
answering flow and records every stage for the console's pipeline and evidence; its native answer is returned as-is.
Only the retrieval top-k is shared (TOP_K = 5); prompts, context construction, reader model and answer flow remain the
method's own. An answered exchange is offered to its memory in the background, the way the method takes in a new
interaction; a question to the same memory meanwhile waits for it.

An adapter is a class Memory(directory, info) with
  prepare()                                         (class method) start the local services the method needs
  ingest(turn, following)                           add one normalized history turn (mira_mem.web_memory.normalize_history);
                                                    False while it is held back with later turns (following: the next
                                                    turn or None)
  retrieve(question, images, day, user)             Retrieval: stages, items, context text and context images
  offer(question, answer, images, day, user)        {"status": "stored" | "skipped", "reason": ...}
  counts()                                          {name: number} shown with the memory
  save(), close()
"""
import contextlib
import dataclasses
import fcntl
import importlib
import os
from pathlib import Path
import queue
import sys
import threading
import time

from mira_mem.web_memory import dump, read_json, stamp

from . import services
from .web_memory import METHODS, BaselineRepository


@dataclasses.dataclass
class Retrieval:
    """stages: [{key, label, seconds, summary}] in order; items: [{id, kind, title, text, image, meta, stage, score}],
    image a path inside the memory directory; context: the method's native memory text; images: [(label, absolute path
    or data URL)]. details holds method-specific evidence such as graph matches and query-image captions;
    reader_question optionally includes the method's interpretation of the current message. answer is the method's
    native answer, produced by its own question-answering flow."""
    stages: list
    items: list
    context: str
    images: list = dataclasses.field(default_factory=list)
    details: dict = dataclasses.field(default_factory=dict)
    reader_question: str | None = None
    reader_query_images: bool = True
    answer: str | None = None


class Stopwatch:
    """Records the stages of one retrieval in order."""

    def __init__(self):
        self.stages = []

    def stage(self, key, label, start, summary=""):
        self.stages.append({"key": key, "label": label, "seconds": round(time.perf_counter() - start, 4), "summary": summary})


def relative(directory, path):
    """An image inside this memory, including a rebased immutable seed attachment."""
    try:
        directory, target = Path(directory).resolve(), Path(path).resolve()
        if target.is_relative_to(directory):
            return target.relative_to(directory).as_posix()
        manifest = directory / "console.json"
        info = read_json(manifest) if manifest.is_file() else {}
        for original in info.get("demo_path_aliases", []):
            base = Path(original).resolve()
            if target.is_relative_to(base):
                local = directory / target.relative_to(base)
                if local.is_file():
                    return local.relative_to(directory).as_posix()
        return None
    except (ValueError, TypeError, OSError):
        return None


class Session:
    def __init__(self, repo, identifier, adapter):
        self.identifier, self.directory = identifier, repo.directory(identifier)
        self.lock = threading.Lock()            # the job and ingestion threads take turns on one memory
        self.memory = adapter(self.directory, read_json(self.directory / "console.json"))


class Sessions:
    def __init__(self, repo, adapter):
        self.repo, self.adapter, self.guard, self.open = repo, adapter, threading.Lock(), {}

    def get(self, identifier):
        with self.guard:
            if identifier not in self.open:
                self.open[identifier] = Session(self.repo, identifier, self.adapter)
            return self.open[identifier]

    def drop(self, identifier):
        with self.guard:
            session = self.open.pop(identifier, None)
        if session:
            try:
                session.memory.close()
            except Exception:
                pass

    def release_removed(self):
        """Close memories whose working copy a newer demo import removed, once no thread is using them."""
        with self.guard:
            removed = [(key, session) for key, session in self.open.items() if not (self.repo.home / key).exists()]
        for identifier, session in removed:
            if session.lock.acquire(blocking=False):
                try:
                    self.drop(identifier)
                finally:
                    session.lock.release()


class Ingestor(threading.Thread):
    """Offers answered exchanges to their memories, one at a time, after the answer is shown. ingest.json counts the
    exchanges still on their way and records how the last one ended."""

    def __init__(self, repo):
        super().__init__(daemon=True)
        self.repo, self.queue, self.guard, self.active = repo, queue.Queue(), threading.Lock(), {}

    def record(self, identifier, last=None):
        with self.guard, contextlib.suppress(OSError, ValueError):   # a removed working copy has nothing to record
            path = self.repo.directory(identifier) / "ingest.json"
            state = read_json(path) if path.is_file() else {}
            state["active"] = self.active.get(identifier, 0)
            if last:
                state["last"] = last
            dump(path, state)

    def submit(self, session, question, answer, day, user, images=()):
        with self.guard:
            self.active[session.identifier] = self.active.get(session.identifier, 0) + 1
        self.record(session.identifier)
        self.queue.put((session, question, answer, day, user, list(images)))

    def run(self):
        while True:
            session, question, answer, day, user, images = self.queue.get()
            last = {"status": "failed", "at": stamp()}
            try:
                if not (self.repo.home / session.identifier).exists():
                    continue                    # the working copy was removed by a newer demo import
                with session.lock:
                    result = session.memory.offer(question, answer, images, day, user)
                    session.memory.save()
                    self.repo.update_info(session.identifier, counts=session.memory.counts())
                last = {**result, "at": stamp()}
            except Exception as error:
                last = {"status": "failed", "error": str(error)[:500], "at": stamp()}
            finally:
                with self.guard:
                    self.active[session.identifier] -= 1
                self.record(session.identifier, last)
                self.queue.task_done()


def evidence(question, query_images, retrieval, reader=None):
    # Keep method-specific traces available to richer views while every baseline exposes the same pipeline/items.
    details = dict(retrieval.details)
    described = {image["id"]: image for image in details.pop("query_images", [])}
    images = [{**image, **described.get(image["id"], {})} for image in query_images]
    return {**details, "question": question, "query_images": images, "stages": retrieval.stages, "items": retrieval.items,
            "reader": reader}


def ask(job, session, ingestor, progress, name):
    question, images = job["question"].strip(), job.get("images") or []
    user = read_json(session.directory / "console.json").get("user") or "User"
    query_images = [{"id": image["id"], "image": relative(session.directory, image["path"])} for image in images]
    started = time.perf_counter()
    with session.lock:
        progress(phase="Retrieving memories", stage="retrieval")
        retrieval = session.memory.retrieve(question, images, job["date"], user)
    progress(phase="Generating the answer", stage="answer", result={"evidence": evidence(question, query_images, retrieval)})
    # The method's own question-answering flow produced the answer. Nothing shared rewrites it: the only
    # common setting is the retrieval top-k. Its latency is included in the retrieval span.
    answer = retrieval.answer
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError(f"{name} returned no answer")
    progress(stage="update", result={"answer": answer, "evidence": evidence(question, query_images, retrieval,
                                                                            {"seconds": round(time.perf_counter() - started, 4)})},
             answer_partial="")
    ingestor.submit(session, question, answer, job["date"], user, images)


def ingest(job, repo, sessions, progress):
    """Builds the memory from its imported chat history, one turn at a time, saved after every turn so that a
    stopped ingestion resumes there."""
    identifier = job["memory_id"]
    directory = repo.directory(identifier)
    turns, done = read_json(directory / "turns.json"), read_json(directory / "console.json").get("turns_done", 0)
    session = sessions.get(identifier)
    progress(phase="Ingesting the chat history", completed=done, total=len(turns))
    with session.lock:
        for i in range(done, len(turns)):
            stored = session.memory.ingest(turns[i], turns[i + 1] if i + 1 < len(turns) else None)
            session.memory.save()
            if stored is not False:             # an adapter that holds turns back resumes from the first one held
                repo.update_info(identifier, turns_done=i + 1, counts=session.memory.counts())
            progress(completed=i + 1)
    repo.update_info(identifier, status="ready")


def run(repo, job, sessions, ingestor, name):
    identifier = job["memory_id"]
    directory = repo.directory(identifier)

    def progress(**values):
        job.update(values, updated_at=stamp())
        dump(directory / "job.json", job)

    try:
        progress(status="running", phase="Retrieving memories" if job["action"] == "ask" else "Ingesting the chat history")
        if job["action"] == "ingest":
            ingest(job, repo, sessions, progress)
        else:
            ask(job, sessions.get(identifier), ingestor, progress, name)
        progress(status="completed", phase="Complete", finished_at=stamp())
    except Exception as error:
        progress(status="failed", phase="Job failed", error=str(error)[:1000], finished_at=stamp())
        if job["action"] == "ingest":
            repo.update_info(identifier, status="history_ready")
        sessions.drop(identifier)              # reopened from disk by the next job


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


def warm_memories(repo, sessions):
    """Open the prepared demo stores before reporting ready, keeping them resident for chat."""
    from mira_mem.demo import demo_list
    for info in demo_list(repo):
        if info.get("status") == "ready":
            sessions.get(info["id"])


def serve(method, root, home):
    repo = BaselineRepository(root, method, home)
    lock = (repo.home / "service.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return                                  # another service already serves these memories
    state = {"pid": os.getpid(), "status": "loading", "started_at": stamp()}
    dump(repo.home / "service.json", state)
    try:
        adapter = importlib.import_module(f"baselines.{method}").Memory
        adapter.prepare()                       # the local services this method needs
        sessions, ingestor = Sessions(repo, adapter), Ingestor(repo)
        warm_memories(repo, sessions)
    except Exception as error:
        dump(repo.home / "service.json", {**state, "status": "failed", "error": str(error)[:1000]})
        raise
    ingestor.start()
    dump(repo.home / "service.json", {**state, "status": "ready", "ready_at": stamp()})
    while True:
        from mira_mem.web_prepare import prepare_pending
        sessions.release_removed()
        prepare_pending(repo, sessions.get)
        for job in queued(repo):
            try:
                run(repo, job, sessions, ingestor, METHODS[method])
            except Exception as error:          # a broken job must not stop the service
                print(f"job {job['id']} failed outside its handler: {error}", flush=True)
        time.sleep(0.3)


if __name__ == "__main__":
    serve(*sys.argv[1:4])
