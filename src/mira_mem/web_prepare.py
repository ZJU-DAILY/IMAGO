"""Internal per-memory preparation, consumed by the resident worker's own thread."""
import fcntl
import os
from .web_memory import dump, read_json, stamp


def readiness(repo, identifier, service):
    if not identifier or service.get("status") != "ready":
        return service
    directory = repo.directory(identifier)
    with (directory / "prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = directory / "prepare.json"
        state = read_json(path) if path.is_file() else {}
        if state.get("pid") != service["pid"]:
            state = {"pid": service["pid"], "memory_id": identifier, "status": "queued", "at": stamp()}
            dump(path, state)
        return {**service, "memory_id": identifier,
                "status": "ready" if state["status"] == "ready" else "failed" if state["status"] == "failed" else "loading",
                **({"error": "The memory could not be prepared"} if state["status"] == "failed" else {})}


def prepare_pending(repo, open_memory):
    for path in repo.home.glob("*/prepare.json"):
        try:
            state = read_json(path)
            if state.get("pid") != os.getpid() or state.get("status") != "queued":
                continue
            dump(path, {**state, "status": "running"})
            try:
                open_memory(state["memory_id"])
                status = "ready"
            except Exception as error:
                print(f"Memory preparation failed: {type(error).__name__}", flush=True)
                status = "failed"
            dump(path, {**state, "status": status, "at": stamp()})
        except (OSError, ValueError, KeyError):
            continue
