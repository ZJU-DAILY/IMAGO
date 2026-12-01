"""Prepared Baking seeds and independent working copies for each demo import."""
import contextlib
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import uuid

SCENARIO = "Baking_Dessert_Daily_Life_Skill"
ARCHIVE_NAME = SCENARIO + ".zip"
STAGES = ["Resolve format", "Replay history", "Train community model", "Preparing for chat"]


def visible(info):
    return info.get("name") == SCENARIO or info.get("scenario") == SCENARIO


def _active(root):
    path = Path(root) / "runs/demo-active.json"
    return json.loads(path.read_text()) if path.is_file() else None


def demo_list(repo):
    """Expose only the current demo."""
    active = _active(repo.root) if hasattr(repo, "root") else None
    if active:
        method = getattr(repo, "method", "mira")
        identifier = active["ids"].get(method)
        return [repo.info(identifier)] if identifier else []
    return [info for info in repo.list() if visible(info)]


def _repositories(root):
    from .web_memory import Repository
    from baselines.web_memory import BaselineRepository, METHODS
    return {"mira": Repository(root), **{method: BaselineRepository(root, method) for method in METHODS}}


def _describe(root, ids=None):
    infos = {}
    for method, repo in _repositories(root).items():
        candidates = [repo.info(ids[method])] if ids else demo_list(repo)
        candidates = [info for info in candidates if info.get("status") == "ready"]
        if len(candidates) != 1:
            raise ValueError(f"The prepared Baking memory is unavailable or ambiguous ({method})")
        infos[method] = candidates[0]
    return {"scenario": SCENARIO, "archive_name": ARCHIVE_NAME, "simulated": True,
            "stages": STAGES, "stage_duration_ms": 2500,
            "mira": infos.pop("mira"), "baselines": infos}


def demo_memories(root):
    """Read the currently selected demo without resetting or copying it."""
    return _describe(root)


def _rewrite_files(directory, mapping):
    """Rebase native paths, including MMA's extensionless .mma/config database settings."""
    for path in directory.rglob("*"):
        if not path.is_file() or (path.suffix not in (".json", ".jsonl", ".yaml", ".yml", ".toml", ".ini", ".conf", ".cfg") and path.name != "config"):
            continue
        text = path.read_text(encoding="utf-8")
        updated = text
        for old, new in mapping.items():
            updated = updated.replace(old, new)
        if updated != text:
            path.write_text(updated, encoding="utf-8")
    for path in directory.rglob("*"):
        if not path.is_file() or path.suffix not in (".db", ".sqlite3", ".sqlite"):
            continue
        with path.open("rb") as handle:
            if handle.read(16) != b"SQLite format 3\x00":
                continue
        with contextlib.closing(sqlite3.connect(path)) as db:
            # Binary native vector indices are copied verbatim. Only textual paths
            # are changed; no native embeddings or record identifiers are rebuilt.
            tables = [row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
            for table in tables:
                quoted = '"' + table.replace('"', '""') + '"'
                for column in db.execute(f"PRAGMA table_info({quoted})").fetchall():
                    if not any(kind in column[2].upper() for kind in ("TEXT", "CHAR", "JSON")):
                        continue
                    field = '"' + column[1].replace('"', '""') + '"'
                    for old, new in mapping.items():
                        db.execute(f"UPDATE {quoted} SET {field}=replace({field},?,?) WHERE typeof({field})='text' AND instr({field},?)>0", (old, new, old))
            db.commit()


def _memos(root, operation, snapshot, user_id):
    """Use VisualMem's installed Postgres driver, without loading any model."""
    command = [str(Path(root) / ".venvs/visualmem/bin/python"), "-m", "baselines.demo_memos"]
    result = subprocess.run(command, input=json.dumps({"root": str(root), "op": operation,
                            "snapshot": str(snapshot), "user_id": user_id}), text=True,
                            capture_output=True, timeout=60, cwd=root,
                            env={**os.environ, "PYTHONPATH": str(Path(root) / "src")})
    if result.returncode:
        raise RuntimeError("Could not prepare the independent VisualMem text store")


def _copies(repos, keep=None):
    """Working copies linked into the consoles, except those of session keep: (method, link, directory, manifest).
    A dangling link counts; a linked memory that is not a demo copy does not."""
    found = []
    for method, repo in repos.items():
        for link in repo.home.iterdir():
            if not link.is_symlink() or not re.fullmatch(r"[a-f0-9]{32}", link.name):
                continue
            directory = link.resolve()
            try:
                manifest = json.loads((directory / "console.json").read_text())
            except (OSError, ValueError):
                manifest = {}
            if directory.exists() and manifest.get("source") != "demo-copy":
                continue
            if keep and manifest.get("demo_session") == keep:
                continue
            found.append((method, link, directory, manifest))
    return found


def _answering(repo, identifier):
    with contextlib.suppress(OSError, ValueError, KeyError):
        job = repo.job(identifier)              # a job whose worker died is reported failed
        return bool(job) and job["status"] in ("queued", "running")
    return False


def _busy(repo, identifier):
    """Still answering a question, or still storing an answered exchange (counted while its worker is alive)."""
    with contextlib.suppress(OSError, ValueError, KeyError):
        info = repo.info(identifier)
        job = info.get("job")
        return bool(job and job["status"] in ("queued", "running")) or bool((info.get("update") or {}).get("active"))
    return False


def _retire(root, repos, seed, keep):
    """Remove every working copy except session keep: its console links, its VisualMem text namespace and its
    files, including session folders no console links to any more. A session with a copy still at work is left
    whole, and so is one whose text namespace could not be discarded; the next import removes them. The seeds and
    their text namespace are never touched."""
    sessions_root = Path(seed["sessions_root"]).resolve()
    templates = [Path(template["path"]).resolve() for template in seed["templates"].values()]
    protected = {template.get("visual_store_user_id") for template in seed["templates"].values()}
    groups = {}                                 # session folder (None: unknown) -> its links, namespaces, busy flag

    def group(workspace):
        return groups.setdefault(workspace, {"links": [], "namespaces": set(), "busy": False})

    for method, link, directory, manifest in _copies(repos, keep):
        session = manifest.get("demo_session")
        entry = group(directory.parent if session and directory.parent.name == session else None)
        entry["links"].append(link)
        if method == "visualmem" and manifest.get("source", "demo-copy") == "demo-copy":
            entry["namespaces"].add("visualmem_" + link.name)
        entry["busy"] = entry["busy"] or (directory.exists() and _busy(repos[method], link.name))
    if sessions_root.is_dir():
        for workspace in sessions_root.iterdir():
            if workspace.is_dir() and re.fullmatch(r"[a-f0-9]{32}", workspace.name) and workspace.name != keep:
                entry = group(workspace)
                with contextlib.suppress(OSError, ValueError, KeyError):
                    manifest = json.loads((workspace / "visualmem/console.json").read_text())
                    if manifest.get("source") == "demo-copy":
                        entry["namespaces"].add("visualmem_" + manifest["id"])
    for workspace, entry in groups.items():
        if entry["busy"]:
            continue
        for link in entry["links"]:
            link.unlink(missing_ok=True)
        discarded = True
        for user in entry["namespaces"] - protected:
            try:
                _memos(root, "discard", seed["memos_snapshot"], user)
            except Exception as error:
                discarded = False
                print(f"Could not discard demo text namespace {user}: {error}", file=sys.stderr)
        if (workspace is None or not discarded or workspace == sessions_root
                or any(workspace == t or workspace in t.parents or t in workspace.parents for t in templates)):
            continue
        shutil.rmtree(workspace, ignore_errors=True)


def _copy_template(method, template, destination, identifier, session):
    from .web_memory import dump, stamp
    source = Path(template["path"]).resolve()
    shutil.copytree(source, destination, ignore=shutil.ignore_patterns("*.lock", "*-wal", "*-shm", "*.tmp"))
    for copied in [destination, *destination.rglob("*")]:
        copied.chmod(copied.stat().st_mode | 0o200)
    mapping = {str(source): str(destination)}
    mapping.update({str(old): str(destination) for old in template.get("path_aliases", [])})
    _rewrite_files(destination, mapping)
    manifest = json.loads((destination / "console.json").read_text())
    manifest.update(id=identifier, name=SCENARIO, source="demo-copy", status="ready",
                    created_at=stamp(), updated_at=stamp(), demo_session=session,
                    demo_path_aliases=list(mapping))
    if method == "visualmem":
        manifest["visual_store_user_id"] = template["visual_store_user_id"]
    for name in ("job.json", "ingest.json", "update.json", "insights.json", "prepare.json",
                 "sessions.json", "sessions.lock"):
        (destination / name).unlink(missing_ok=True)
    shutil.rmtree(destination / "title-cache", ignore_errors=True)
    dump(destination / "console.json", manifest)


def open_demo(root):
    """Create all five working copies from the read-only seeds, atomically publish the new import, then remove
    every earlier working copy, so no earlier conversation reaches the new one.

    Never copy from the active demo. A failed import leaves the previous selection intact; its cleanup touches
    only directories and namespaces created by this call.
    """
    from .web_memory import Conflict, dump, stamp
    root = Path(root).resolve()
    runs = root / "runs"
    runs.mkdir(exist_ok=True)
    with (runs / "demo-import.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        seed_path = runs / "demo-seed.json"
        if not seed_path.is_file():
            raise ValueError("The original demo seed has not been prepared")
        seed = json.loads(seed_path.read_text())
        repos = _repositories(root)
        if set(seed.get("templates", {})) != set(repos):
            raise ValueError("The demo seed must contain all five methods")
        for method, template in seed["templates"].items():
            if not (Path(template["path"]) / "console.json").is_file():
                raise ValueError(f"Original {method} seed is missing")
        if any(_answering(repos[method], link.name) for method, link, _, _ in _copies(repos)):
            raise Conflict("Wait for the current answer to finish before importing again")
        session = uuid.uuid4().hex
        storage = Path(seed["sessions_root"]).resolve()
        storage.mkdir(parents=True, exist_ok=True)
        workspace = storage / session
        workspace.mkdir()
        ids, links, text_user = {}, [], None
        try:
            # Copies and the remote text namespace are independent work. Join
            # every task before publishing, and before cleaning up any failure.
            ids = {method: uuid.uuid4().hex for method in repos}
            candidate_user = "visualmem_" + ids["visualmem"]
            with ThreadPoolExecutor(max_workers=len(repos) + 1) as pool:
                text_copy = pool.submit(_memos, root, "clone", seed["memos_snapshot"], candidate_user)
                copies = [pool.submit(_copy_template, method, seed["templates"][method], workspace / method,
                                      ids[method], session) for method in repos]
                text_copy.result()
                text_user = candidate_user
                for copied in copies:
                    copied.result()
            for method, repo in repos.items():
                link = repo.home / ids[method]
                link.symlink_to(workspace / method, target_is_directory=True)
                links.append(link)
            result = _describe(root, ids)
            dump(runs / "demo-active.json", {"session": session, "ids": ids, "created_at": stamp()})
        except BaseException:
            if text_user:
                with contextlib.suppress(Exception):
                    _memos(root, "discard", seed["memos_snapshot"], text_user)
            for link in links:
                link.unlink(missing_ok=True)
            shutil.rmtree(workspace)
            raise
        try:
            _retire(root, repos, seed, session)
        except Exception as error:              # the new import is published; leftovers go at the next import
            print(f"Could not remove earlier demo copies: {error}", file=sys.stderr)
        return result
