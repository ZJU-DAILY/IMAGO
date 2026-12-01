"""Baseline memories of the desktop console (Omni-SimpleMem, MMA, M2A, VisualMem): python -m baselines.web_memory, called by Next.js
over stdin/stdout with {"method": ..., "op": ...}.

A memory is runs/console-memories/<method>/<id>/: console.json (name, status, its user's name, the method's counts),
history/ and turns.json (the imported chat history), memory/ (the method's own stores), chat-images/ (question
images), job.json (its latest job) and ingest.json (answered exchanges being added). Reading and importing need
neither models nor the method's packages; questions and ingestion run in the method's resident service
(baselines.web_jobs), in the main .venv for Omni or the method's environment under .venvs/.
"""
import contextlib
import datetime as dt
import fcntl
import json
import importlib
import mimetypes
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import uuid
import zipfile

from PIL import Image

from mira_mem.web_memory import Conflict, dump, encode, import_group, normalize_history, read_json, safe_extract, stamp

METHODS = {"omni": "Omni-SimpleMem", "mma": "MMA", "m2a": "M2A", "visualmem": "VisualMem"}
FILE_ADAPTERS = {"omni": "baselines.omni_store"}
ENVIRONMENTS = {"omni": ".venv", **{method: f".venvs/{method}" for method in METHODS if method != "omni"}}
IMAGE_TYPES = (".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp")


class BaselineRepository:
    def __init__(self, root, method, home=None):
        if method not in METHODS:
            raise ValueError("Unknown memory method")
        self.root, self.method = Path(root).resolve(), method
        self.home = Path(home or self.root / "runs" / "console-memories" / method).resolve()
        self.home.mkdir(parents=True, exist_ok=True)
        module = FILE_ADAPTERS.get(method)
        self.files = importlib.import_module(module).Files(self) if module else None

    def directory(self, identifier):
        if not isinstance(identifier, str) or not re.fullmatch(r"[a-f0-9]{32}", identifier):
            raise ValueError("Invalid memory ID")
        result = self.home / identifier
        if not (result / "console.json").is_file():
            raise ValueError("Memory does not exist")
        return result.resolve()

    @contextlib.contextmanager
    def lock(self, directory):
        with (Path(directory) / "writer.lock").open("a") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise Conflict("This memory is being updated; wait for the current job") from None
            yield

    def create(self, name, source, **values):
        identifier = uuid.uuid4().hex
        directory = self.home / identifier
        directory.mkdir()
        dump(directory / "console.json", {"id": identifier, "name": str(name)[:160], "source": source, "method": self.method,
             "created_at": stamp(), "updated_at": stamp(), "status": "importing", **values})
        return identifier, directory

    def update_info(self, identifier, **values):
        path = self.directory(identifier) / "console.json"
        info = read_json(path)
        info.update(values, updated_at=stamp())
        dump(path, info)

    def info(self, identifier):
        directory = self.directory(identifier)
        result = read_json(directory / "console.json")
        if self.files:
            result = self.files.enrich_info(identifier, result)
        result.setdefault("counts", {})
        if (directory / "job.json").is_file():
            result["job"] = self.job(identifier)
        if (directory / "ingest.json").is_file():
            state = read_json(directory / "ingest.json")
            # Exchanges the service adds in the background; a dead service cannot finish them.
            result["update"] = {"active": state.get("active", 0) if self.service_alive() else 0, "last": state.get("last")}
        return result

    def list(self):
        results = []
        for manifest in self.home.glob("*/console.json"):
            try:
                info = self.info(manifest.parent.name)
                if info["status"] != "importing":
                    results.append(info)
            except (ValueError, OSError, KeyError):
                continue
        return sorted(results, key=lambda r: r["name"].lower())

    def asset(self, identifier, path=None, unit_id=None):
        """An image of a memory (its history or a question's attachment), by its path inside the memory."""
        if unit_id is not None:
            return self.extension("asset", identifier, unit_id)
        directory = self.directory(identifier)
        if path is None:
            raise ValueError("An image path or unit ID is required")
        target = (directory / str(path)).resolve()
        allowed = [directory / "history", directory / "chat-images"]
        if not any(target.is_relative_to(base) for base in allowed) or target.suffix.lower() not in IMAGE_TYPES or not target.is_file():
            if self.files:
                return self.files.asset_path(identifier, path)
            raise ValueError("This image is unavailable")
        return {"path": str(target), "type": mimetypes.guess_type(target.name)[0] or "application/octet-stream"}

    def extension(self, operation, *args, **kwargs):
        handler = getattr(self.files, operation, None) if self.files else None
        if handler is None:
            raise ValueError(f"{METHODS[self.method]} does not support {operation}")
        return handler(*args, **kwargs)

    def structure(self, identifier):
        return self.extension("structure", identifier)

    def adopt(self, source, name, user=None, origin="file", run=None):
        return self.extension("adopt", source, name, user, origin, run)

    def import_memory(self, path, name):
        return self.extension("import_memory", path, name)

    def export(self, identifier):
        return self.extension("export", identifier)

    def import_history(self, path, name, default_date=None, group=None):
        identifier, directory = self.create(name, "history", **import_group(group))
        try:
            bundle = directory / "history"
            bundle.mkdir()
            path = Path(path)
            if path.suffix.lower() == ".zip":
                safe_extract(path, bundle)
                candidates = list(bundle.rglob("*.json"))
                named = [p for p in candidates if p.name == "history.json"]
                if len(named) == 1:
                    candidates = named
                if len(candidates) != 1:
                    raise ValueError("History ZIP must contain one JSON file, or a file named history.json")
                history = candidates[0]
            elif path.suffix.lower() == ".json":
                history = bundle / "history.json"
                shutil.copyfile(path, history)
            else:
                raise ValueError("Chat history must be JSON or a ZIP containing JSON and images")
            turns = normalize_history(read_json(history), history.parent, f"{self.method}_{identifier}", default_date, bundle)
            dump(directory / "turns.json", turns)
            self.update_info(identifier, status="history_ready", user=turns[0]["speakers"]["user"], turns_done=0,
                             total_turns=len(turns), total_images=sum(len(t["user_images"]) + len(t["assistant_images"]) for t in turns))
            return self.info(identifier)
        except Exception:
            shutil.rmtree(directory)
            raise

    def job(self, identifier):
        path = self.directory(identifier) / "job.json"
        if not path.is_file():
            return None
        job = read_json(path)
        if job["status"] in ("queued", "running") and job.get("pid"):
            try:
                os.kill(job["pid"], 0)
                proc = Path(f"/proc/{job['pid']}/stat")
                if proc.exists() and proc.read_text().split(")", 1)[1].strip().startswith("Z"):
                    raise ProcessLookupError()
            except ProcessLookupError:
                job.update(status="failed", error="The worker stopped before finishing. You can retry from the saved progress.", finished_at=stamp())
                dump(path, job)
        return job

    def start_job(self, identifier, action, question=None, day=None, images=()):
        if action not in ("ingest", "ask"):
            raise ValueError("Unsupported job")
        directory = self.directory(identifier)
        info = read_json(directory / "console.json")
        if action == "ingest" and not (directory / "turns.json").is_file():
            raise ValueError("This memory has no imported chat history to ingest")
        if action == "ask":
            if not isinstance(question, str) or not (question.strip() or images):
                raise ValueError("Enter a question or attach an image")
            if len(images) > 8:
                raise ValueError("Attach at most 8 images")
            dt.date.fromisoformat(day)
        with self.lock(self.home):
            if action == "ask" and info["status"] != "ready":
                raise Conflict("Finish ingesting the chat history before asking this memory a question")
            for item in self.home.glob("*/job.json"):
                running = self.job(item.parent.name)
                if running and running["status"] in ("queued", "running"):
                    raise Conflict("Another memory job is using the console worker. Wait for it to finish.")
            job = {"id": uuid.uuid4().hex, "memory_id": identifier, "action": action, "status": "queued", "phase": "Starting",
                   "completed": info.get("turns_done", 0) if action == "ingest" else 0,
                   "total": info.get("total_turns", 0) if action == "ingest" else 0,
                   "started_at": stamp(), "question": question, "date": day, "images": []}
            for upload in images:
                source = Path(upload["path"]).resolve()
                if not source.is_relative_to(self.home / "incoming") or not source.is_file():
                    raise ValueError("Invalid upload location")
                with Image.open(source) as opened:
                    opened.verify()
                target = directory / "chat-images" / (uuid.uuid4().hex + source.suffix.lower())
                target.parent.mkdir(exist_ok=True)
                shutil.move(source, target)
                job["images"].append({"id": "chat_img_" + target.stem[:16], "path": str(target), "name": str(upload.get("name", ""))[:160]})
            try:
                service = self.service()
            except Exception:
                job.update(status="failed", error="Could not start the memory service. Please retry.", finished_at=stamp())
                dump(directory / "job.json", job)
                raise
            job.update(pid=service["pid"], phase="Starting the memory service" if service["status"] == "loading" else "Queued")
            if action == "ingest":
                self.update_info(identifier, status="ingesting")
            dump(directory / "job.json", job)
            return job

    def service_alive(self):
        path = self.home / "service.json"
        state = read_json(path) if path.is_file() else {}
        pid = state.get("pid")
        try:
            return bool(pid and state.get("status") in ("loading", "ready") and b"baselines.web_jobs" in Path(f"/proc/{pid}/cmdline").read_bytes())
        except OSError:
            return False

    def service(self):
        """State of the method's resident service, started in the method's environment if it is not running."""
        path = self.home / "service.json"
        if self.service_alive():
            return read_json(path)
        environment = ENVIRONMENTS[self.method]
        python = self.root / environment / "bin/python"
        if not python.is_file():
            raise RuntimeError(f"The {METHODS[self.method]} environment is not installed ({environment})")
        with (self.home / "service.log").open("ab") as log:
            process = subprocess.Popen([str(python), "-m", "baselines.web_jobs", self.method, str(self.root), str(self.home)],
                stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True, cwd=self.root,
                env={**os.environ, "PYTHONPATH": str(self.root / "src"), "PYTHONUNBUFFERED": "1", "CUDA_VISIBLE_DEVICES": "",
                     "PYTHONHASHSEED": "0"})              # VisualMem keys Qdrant points by hash()
        for _ in range(100):                    # the service publishes its state before opening anything
            time.sleep(0.05)
            state = read_json(path) if path.is_file() else {}
            if state.get("pid") == process.pid:
                return state
        return {"pid": process.pid, "status": "loading"}


def main():
    root = Path(__file__).resolve().parents[2]
    try:
        request = json.load(sys.stdin)
        repo = BaselineRepository(root, request.get("method"))
        op, identifier = request.get("op"), request.get("memory_id")
        if op == "list":
            from mira_mem.demo import demo_list
            result = demo_list(repo)
        elif op in ("import-history", "import-memory"):
            path = Path(request["path"]).resolve()
            if not path.is_relative_to(repo.home / "incoming"):
                raise ValueError("Invalid upload location")
            result = (repo.import_memory(path, request["name"]) if op == "import-memory"
                      else repo.import_history(path, request["name"], request.get("date"), request.get("group")))
        elif op == "structure":
            result = repo.structure(identifier)
        elif op == "export":
            result = repo.export(identifier)
        elif op == "info":
            result = repo.info(identifier)
        elif op == "asset":
            result = repo.asset(identifier, request.get("path"), request.get("unit_id"))
        elif op == "job":
            result = repo.job(identifier)
        elif op == "service":
            from mira_mem.web_prepare import readiness
            result = readiness(repo, identifier, repo.service())
        elif op in ("ingest", "ask"):
            images = request.get("images") or []
            for upload in images:
                if not Path(upload["path"]).resolve().is_relative_to(repo.home / "incoming"):
                    raise ValueError("Invalid upload location")
            result = repo.start_job(identifier, op, request.get("question"), request.get("date"), images)
        else:
            raise ValueError("Unsupported memory operation")
        print(encode({"ok": True, "data": result}))
    except Exception as error:
        status = 409 if isinstance(error, Conflict) else 422 if isinstance(error, (ValueError, KeyError, zipfile.BadZipFile)) else 500
        print(encode({"ok": False, "error": str(error)[:1000], "status": status}))


if __name__ == "__main__":
    main()
