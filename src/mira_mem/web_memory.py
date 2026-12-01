"""Managed, editable memory copies for the desktop console.

This bridge is called by Next.js over stdin/stdout. It never edits a source run.
Model work is isolated in web_jobs so reading/importing a memory needs no GPU.
"""
import contextlib
import datetime as dt
import fcntl
import hashlib
import json
import mimetypes
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import time
import uuid
import zipfile
from PIL import Image

from . import sessions as chat_sessions

GRAPH_KINDS = ("entity", "relation", "fact", "episode", "image", "alignment", "decision")
SCHEMA = """
CREATE TABLE records(kind TEXT, id TEXT, data TEXT NOT NULL,
 revision INTEGER NOT NULL DEFAULT 0, PRIMARY KEY(kind,id));
CREATE TABLE metadata(key TEXT PRIMARY KEY, data TEXT NOT NULL);
CREATE TABLE vectors(key TEXT PRIMARY KEY, data BLOB NOT NULL);
CREATE TABLE calls(id INTEGER PRIMARY KEY, data TEXT NOT NULL);
"""


def import_group(group):
    if group is None:
        return {}
    if not isinstance(group, str) or not re.fullmatch(r"[a-f0-9]{32}", group):
        raise ValueError("Invalid import group")
    return {"group": group}


class Conflict(ValueError):
    pass


def stamp():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def dump(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def connect(path, readonly=True):
    path = Path(path)
    db = sqlite3.connect(path.as_uri() + ("?mode=ro" if readonly else "?mode=rw"), uri=True, timeout=10)
    db.execute("PRAGMA trusted_schema=OFF")
    if readonly:
        db.execute("PRAGMA query_only=ON")
    return db


def meta(db, key, default=None):
    row = db.execute("SELECT data FROM metadata WHERE key=?", (key,)).fetchone()
    return json.loads(row[0]) if row else default


def set_meta(db, key, value):
    db.execute("INSERT OR REPLACE INTO metadata VALUES (?,?)", (key, encode(value)))


def record(db, kind, key):
    row = db.execute("SELECT data FROM records WHERE kind=? AND id=?", (kind, key)).fetchone()
    if not row:
        raise ValueError("Memory record does not exist")
    return json.loads(row[0])


def put(db, kind, row, revision):
    db.execute("INSERT OR REPLACE INTO records VALUES (?,?,?,?)", (kind, row["id"], encode(row), revision))


def without_vectors(value):
    if isinstance(value, dict):
        return {k: without_vectors(v) for k, v in value.items() if k not in ("vector", "grounded_concepts")}
    if isinstance(value, list):
        return [without_vectors(v) for v in value]
    return value


def replace_paths(value, mapping):
    if isinstance(value, dict):
        return {k: replace_paths(v, mapping) for k, v in value.items()}
    if isinstance(value, list):
        return [replace_paths(v, mapping) for v in value]
    return mapping.get(value, value) if isinstance(value, str) else value


def safe_extract(archive, destination):
    destination = Path(destination).resolve()
    with zipfile.ZipFile(archive) as bundle:
        entries = bundle.infolist()
        if len(entries) > 20000 or sum(e.file_size for e in entries) > 2 * 1024**3:
            raise ValueError("Archive exceeds the 2 GB / 20,000 file limit")
        seen = set()
        for item in entries:
            name = item.filename.replace("\\", "/")
            target = (destination / name).resolve()
            if not target.is_relative_to(destination) or target == destination or name in seen:
                raise ValueError("Archive contains an unsafe or duplicate path")
            if (item.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError("Archive symlinks are not supported")
            seen.add(name)
            if item.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(item) as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output)


def validate_graph(graph):
    for kind in GRAPH_KINDS:
        for key, row in graph.get(kind, {}).items():
            if not isinstance(row, dict) or row.get("id") != key:
                raise ValueError(f"Invalid {kind} ID")
    entities = graph["entity"]
    for fact in graph["fact"].values():
        if fact.get("subject_id") not in entities or fact.get("object_id") not in entities:
            raise ValueError("A fact references a missing entity")
        if fact.get("relation_id") not in graph["relation"]:
            raise ValueError("A fact references a missing relation")
    for episode in graph["episode"].values():
        if not isinstance(episode.get("bindings"), list):
            raise ValueError("An episode has no member list")
        ids = [b.get("entity_id") for b in episode["bindings"]]
        if any(key not in entities for key in ids) or len(ids) != len(set(ids)):
            raise ValueError("An episode contains a missing or duplicate entity")
    crop_ids = {}
    for image in graph["image"].values():
        root = image.get("root_id")
        crops = image.get("crops", [])
        parents = {c["id"]: c.get("parent_id") for c in crops}
        if not root or len(parents) != len(crops) or root in parents:
            raise ValueError("Invalid image tree")
        for key in parents:
            seen, current = set(), key
            while current != root:
                if current in seen or current not in parents:
                    raise ValueError("Image tree contains a cycle or missing parent")
                seen.add(current)
                current = parents[current]
        crop_ids[image["id"]] = set(parents) | {root}
    for link in graph["alignment"].values():
        if link.get("entity_id") not in entities or link.get("crop_id") not in crop_ids.get(link.get("image_id"), set()):
            raise ValueError("A visual link references a missing entity or region")


VECTOR_KINDS = ("entity", "relation", "fact", "episode")


def load_graph(db, vectors=True):
    """Graph records by kind. vectors=False drops each row's top-level embedding without decoding
    it; such rows must not be written back without restoring it."""
    from .util import loads_without_vector
    def decoder(kind):
        return json.loads if vectors or kind not in VECTOR_KINDS else loads_without_vector
    return {kind: {key: decode(data) for decode in [decoder(kind)] for key, data in db.execute(
        "SELECT id,data FROM records WHERE kind=?", (kind,))} for kind in GRAPH_KINDS}


def copy_database(source, target):
    # Recreate the known schema instead of accepting triggers/views from an upload.
    with contextlib.closing(connect(source)) as old, contextlib.closing(sqlite3.connect(target)) as new:
        old.execute("BEGIN")
        tables = {row[0] for row in old.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not {"records", "metadata"} <= tables:
            raise ValueError("This is not a MIRA-MEM memory database")
        if old.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise ValueError("The uploaded memory database is damaged")
        new.executescript(SCHEMA)
        for table, fields in (("records", "kind,id,data,revision"), ("metadata", "key,data"),
                              ("vectors", "key,data"), ("calls", "id,data")):
            if table not in tables:
                continue
            cursor = old.execute(f"SELECT {fields} FROM {table}")
            marks = ",".join("?" for _ in fields.split(","))
            while rows := cursor.fetchmany(128):
                new.executemany(f"INSERT INTO {table} VALUES ({marks})", rows)
        if not isinstance(meta(new, "scenario"), str):
            raise ValueError("Memory is missing its scenario metadata")
        validate_graph(load_graph(new, vectors=False))
        new.commit()


def normalize_history(document, directory, scenario, default_date=None, asset_root=None):
    """Normalize MemGallery or {turns:[...]} JSON without inventing dates/replies."""
    directory = Path(directory).resolve()
    asset_root = Path(asset_root or directory).resolve()
    speakers = {"user": "User", "assistant": "Assistant"}
    if isinstance(document, dict):
        speakers.update(document.get("speakers", {}))
        name = document.get("character_profile", {}).get("name")
        if name:
            speakers["user"] = name
    if not all(isinstance(v, str) and v.strip() for v in speakers.values()):
        raise ValueError("Speaker names must be nonempty text")
    if isinstance(document, dict) and "multi_session_dialogues" in document:
        rows = [{**row, "session_id": session["session_id"], "date": session["date"]}
                for session in document["multi_session_dialogues"] for row in session["dialogues"]]
    else:
        rows = document if isinstance(document, list) else document.get("turns")
    if not isinstance(rows, list) or not rows or len(rows) > 10000:
        raise ValueError("Use MemGallery JSON or a nonempty turns array (up to 10,000 rounds)")
    turns, seen, image_paths = [], set(), {}
    for ordinal, row in enumerate(rows):
        if not isinstance(row, dict) or not isinstance(row.get("user"), str) or not isinstance(row.get("assistant"), str):
            raise ValueError(f"Round {ordinal + 1} needs user and assistant text")
        tid = str(row.get("id", row.get("round", ordinal + 1)))
        if tid in seen:
            raise ValueError(f"Duplicate round ID: {tid}")
        seen.add(tid)
        day = row.get("date") or default_date
        if not isinstance(day, str):
            raise ValueError(f"Round {tid} has no date; provide dates or choose a fallback date")
        try:
            day = dt.date.fromisoformat(day).isoformat()
        except ValueError:
            raise ValueError(f"Round {tid} needs a YYYY-MM-DD date") from None
        attachments = {}
        for role in ("user", "assistant"):
            files = row.get(role + "_images", [])
            if role == "user" and "input_image" in row:
                paths, ids = row["input_image"], row.get("image_id", [])
                paths = [paths] if isinstance(paths, str) else paths
                ids = [ids] if isinstance(ids, str) else ids
                if len(paths) != len(ids):
                    raise ValueError(f"Unaligned image IDs and paths at round {tid}")
                files = [{"id": iid, "path": path} for iid, path in zip(ids, paths)]
            if not isinstance(files, list):
                raise ValueError("Image attachments must be arrays")
            attachments[role] = []
            for index, attachment in enumerate(files):
                attachment = {"path": attachment} if isinstance(attachment, str) else attachment
                path = (directory / attachment.get("path", "")).resolve()
                if not path.is_relative_to(asset_root) or not path.is_file() or path.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"):
                    raise ValueError(f"Missing/invalid image at round {tid}; upload a ZIP containing the JSON and images")
                iid = str(attachment.get("id", f"{tid}_{role}_{index}"))
                if iid in image_paths and image_paths[iid] != str(path):
                    raise ValueError("One image ID refers to different files")
                image_paths[iid] = str(path)
                attachments[role].append({"id": iid, "key": f"{scenario}::{iid}", "path": str(path),
                    "turn_id": tid, "role": role, "attachment_origin": "console_history"})
        turns.append({"id": tid, "key": f"{scenario}::{tid}", "scenario": scenario,
            "session_id": str(row.get("session_id", "session-1")), "date": day, "date_precision": "day",
            "ordinal": ordinal, "user": row["user"], "assistant": row["assistant"],
            "user_images": attachments["user"], "assistant_images": attachments["assistant"],
            "source_file": str(directory / "history.json"), "speakers": dict(speakers)})
    return turns


class Repository:
    def __init__(self, root, home=None):
        self.root = Path(root).resolve()
        self.home = Path(home or self.root / "runs" / "console-memories").resolve()
        self.home.mkdir(parents=True, exist_ok=True)

    def directory(self, identifier):
        if not isinstance(identifier, str) or not re.fullmatch(r"[a-f0-9]{32}", identifier):
            raise ValueError("Invalid memory ID")
        result = self.home / identifier
        if not (result / "console.json").is_file():
            raise ValueError("Memory does not exist")
        return result.resolve()

    @contextlib.contextmanager
    def lock(self, directory, wait=False):
        with (Path(directory) / "writer.lock").open("a") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
            except BlockingIOError:
                raise Conflict("This memory is being updated; wait for the current job") from None
            yield

    def create(self, name, source, **values):
        identifier = uuid.uuid4().hex
        directory = self.home / identifier
        directory.mkdir()
        dump(directory / "console.json", {"id": identifier, "name": str(name)[:160], "source": source,
             "created_at": stamp(), "updated_at": stamp(), "status": "importing", **values})
        return identifier, directory

    def info(self, identifier):
        directory = self.directory(identifier)
        result = read_json(directory / "console.json")
        if (directory / "memory.sqlite3").is_file():
            with contextlib.closing(connect(directory / "memory.sqlite3")) as db:
                result["revision"] = meta(db, "revision", 0)
                result["scenario"] = meta(db, "scenario")
                result["counts"] = dict(db.execute("SELECT kind,count(*) FROM records GROUP BY kind"))
                result["pending"] = len(meta(db, "pending", []))
        if (directory / "job.json").is_file():
            result["job"] = self.job(identifier)
        if (directory / "update.json").is_file():
            batches = read_json(directory / "update.json")["batches"]
            # Topic caches the service commits in the background; a dead service cannot finish them.
            alive = self.service_alive()
            result["update"] = {"active": sum(b["status"] in ("queued", "running") for b in batches) if alive else 0,
                                "last": batches[-1] if batches else None}
        return result

    def update_info(self, identifier, **values):
        path = self.directory(identifier) / "console.json"
        info = read_json(path)
        info.update(values, updated_at=stamp())
        dump(path, info)

    def sessions(self, identifier):
        return chat_sessions.session_listing(self.directory(identifier))

    def create_session(self, identifier, title=None):
        return {"session": chat_sessions.create_session(self.directory(identifier), title)}

    def session_history(self, identifier, session_id):
        return chat_sessions.history(self.directory(identifier), session_id)

    def select_session(self, identifier, session_id):
        return chat_sessions.select_session(self.directory(identifier), session_id)

    def title_session(self, identifier, session_id):
        return {"session": chat_sessions.title_session(self.root, self.directory(identifier), session_id)}

    def list(self):
        results = []
        for manifest in self.home.glob("*/console.json"):
            try:
                info = self.info(manifest.parent.name)
                if info["status"] != "importing":
                    results.append(info)
            except (ValueError, sqlite3.Error):
                continue
        return sorted(results, key=lambda r: r["name"].lower())

    def import_memory(self, path, name, source="file"):
        path = Path(path)
        identifier, directory = self.create(name, source)
        try:
            source_db, bundle_root = path, None
            if path.suffix.lower() == ".zip":
                bundle_root = directory / "bundle"
                safe_extract(path, bundle_root)
                databases = list(bundle_root.rglob("memory.sqlite3"))
                if len(databases) != 1:
                    raise ValueError("A memory ZIP must contain exactly one memory.sqlite3")
                source_db = databases[0]
                bundle_root = source_db.parent
            elif path.suffix.lower() not in (".sqlite3", ".db"):
                raise ValueError("Choose a MIRA-MEM .sqlite3 database or exported .zip package")
            copy_database(source_db, directory / "memory.sqlite3")
            if bundle_root:
                with contextlib.closing(connect(directory / "memory.sqlite3", False)) as db:
                    mapping = {}
                    for _, data in db.execute("SELECT id,data FROM records WHERE kind='image'"):
                        image = json.loads(data)
                        for item in [image] + image.get("crops", []):
                            for field in ("path", "mask_path"):
                                old = item.get(field)
                                if isinstance(old, str) and not Path(old).is_absolute():
                                    new = (bundle_root / old).resolve()
                                    if not new.is_relative_to(bundle_root.resolve()) or not new.is_file():
                                        raise ValueError("Memory ZIP is missing a referenced asset")
                                    mapping[old] = str(new)
                    self.rewrite_paths(db, mapping)
                    db.commit()
            self.update_info(identifier, status="ready")
            return self.info(identifier)
        except Exception:
            # Only this newly allocated, verified directory can be removed.
            shutil.rmtree(directory)
            raise

    def import_history(self, path, name, default_date=None, group=None):
        """group ties the memories one history import creates for each method of the console."""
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
            scenario = "console_" + identifier
            turns = normalize_history(read_json(history), history.parent, scenario, default_date, bundle)
            dump(directory / "turns.json", turns)
            with contextlib.closing(sqlite3.connect(directory / "memory.sqlite3")) as db:
                db.executescript(SCHEMA)
                set_meta(db, "scenario", scenario)
                set_meta(db, "revision", 0)
                db.commit()
            self.update_info(identifier, status="history_ready", total_turns=len(turns),
                total_images=sum(len(t["user_images"]) + len(t["assistant_images"]) for t in turns))
            return self.info(identifier)
        except Exception:
            shutil.rmtree(directory)
            raise

    @staticmethod
    def rewrite_paths(db, mapping):
        if not mapping:
            return
        rows = db.execute("SELECT kind,id,data FROM records").fetchall()
        for kind, key, data in rows:
            value = replace_paths(json.loads(data), mapping)
            updated = encode(value)
            if updated != data:
                db.execute("UPDATE records SET data=? WHERE kind=? AND id=?", (updated, kind, key))

    def graph(self, identifier):
        from echo.graph import build, community_associations

        directory = self.directory(identifier)
        with contextlib.closing(connect(directory / "memory.sqlite3")) as db:
            db.execute("BEGIN")
            # The view never shows embeddings, and ECHO's topology ignores them.
            graph = load_graph(db, vectors=False)
            # Reuse ECHO's exact training/inference topology, including its blocked
            # speaker rules. Row order must match Store.all(), including hub ties.
            # Image features are irrelevant to membership and need not be converted.
            records = {kind: {} for kind in ("entity", "fact", "episode", "image", "alignment", "turn", "commit")}
            for kind, key in db.execute(
                    "SELECT kind,id FROM records WHERE kind IN ('entity','fact','episode') ORDER BY rowid"):
                records[kind][key] = graph[kind][key]
            for kind, data in db.execute(
                    "SELECT kind,data FROM records WHERE kind IN ('turn','commit') ORDER BY rowid"):
                row = json.loads(data)
                records[kind][row["id"]] = row
            topology = build(records)
            turns = list(records["turn"].values())
            shown = {kind: [without_vectors(row) for row in rows.values()]
                     for kind, rows in graph.items() if kind != "decision"}
            shown["groups"] = [topology.ref(i) for i in range(topology.n_ent, topology.n_nodes)]
            shown["associations"] = community_associations(topology, range(topology.n_nodes))
            return {"memory": self.info(identifier), "revision": meta(db, "revision", 0),
                "graph": shown,
                "turns": [{"id": t["id"], "date": t.get("date"), "session_id": t.get("session_id"),
                           "summary": t.get("user", "")[:160]} for t in turns]}

    def detail(self, identifier, kind, key):
        if kind not in (*GRAPH_KINDS, "turn", "web_edit"):
            raise ValueError("Unsupported record type")
        with contextlib.closing(connect(self.directory(identifier) / "memory.sqlite3")) as db:
            if kind in VECTOR_KINDS:
                from .util import loads_without_vector
                row = db.execute("SELECT data FROM records WHERE kind=? AND id=?", (kind, key)).fetchone()
                if not row:
                    raise ValueError("Memory record does not exist")
                return without_vectors(loads_without_vector(row[0]))
            return without_vectors(record(db, kind, key))

    def asset_path(self, path, directory):
        path = Path(path).resolve()
        roots = [Path(directory).resolve(), self.root / "data", self.root / "runs"]
        if not any(path.is_relative_to(root.resolve()) for root in roots) or path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".npz") or not path.is_file():
            raise ValueError("Image asset is unavailable; import a memory ZIP containing its assets")
        return path

    def asset(self, identifier, image_id, crop_id=None):
        directory = self.directory(identifier)
        with contextlib.closing(connect(directory / "memory.sqlite3")) as db:
            try:
                image = record(db, "image", image_id)
            except ValueError:
                # A completed chat may still be in its interaction cache. Its original
                # attachment is usable before graph extraction; regions require a graph record.
                if crop_id:
                    raise
                image = record(db, "image_cache", image_id)
            item = next((c for c in image.get("crops", []) if c["id"] == crop_id), None) if crop_id else image
            if item is None:
                raise ValueError("Image region does not exist")
            path = self.asset_path(item["path"], directory)
            return {"path": str(path), "type": mimetypes.guess_type(path.name)[0] or "application/octet-stream"}

    def export(self, identifier):
        directory = self.directory(identifier)
        with self.lock(directory):
            export_dir = directory / "exports" / uuid.uuid4().hex
            export_dir.mkdir(parents=True)
            snapshot = export_dir / "memory.sqlite3"
            copy_database(directory / "memory.sqlite3", snapshot)
            assets, missing = {}, []
            with contextlib.closing(connect(snapshot, False)) as db:
                for row in db.execute("SELECT data FROM records WHERE kind='image'"):
                    image = json.loads(row[0])
                    for item in [image] + image.get("crops", []):
                        for field in ("path", "mask_path"):
                            old = item.get(field)
                            if not old or old in assets:
                                continue
                            try:
                                safe = self.asset_path(old, directory)
                            except ValueError:
                                missing.append(str(old))
                                continue
                            assets[old] = (safe, "assets/" + hashlib.sha256(old.encode()).hexdigest()[:20] + safe.suffix.lower())
                if missing:
                    raise ValueError(f"Cannot export a complete package: {len(missing)} image assets are missing. Import the original memory with its assets first.")
                self.rewrite_paths(db, {old: name for old, (_, name) in assets.items()})
                db.commit()
            bundle = export_dir / "memory.mira.zip"
            with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
                archive.write(snapshot, "memory.sqlite3")
                for safe, name in assets.values():
                    archive.write(safe, name)
                archive.writestr("manifest.json", encode({"format": "mira-memory-v1", "exported_at": stamp(),
                    "name": self.info(identifier)["name"], "assets": len(assets)}))
            snapshot.unlink()
            return {"path": str(bundle), "filename": "memory.mira.zip"}

    def revise(self, identifier, kind, key, patch, revision, embed=None, *, confirmation=None):
        if kind not in ("entity", "episode", "fact", "image", "crop") or not isinstance(patch, dict):
            raise ValueError("This record type cannot be edited")
        directory = self.directory(identifier)
        with self.lock(directory), contextlib.closing(connect(directory / "memory.sqlite3", False)) as db:
            if read_json(directory / "console.json")["status"] != "ready":
                raise Conflict("Finish replay before revising this memory")
            job = self.job(identifier)
            if job and job["status"] in ("queued", "running"):
                raise Conflict("Wait for the current memory job before revising")
            current = meta(db, "revision", 0)
            if revision != current:
                raise Conflict("Memory changed since you opened this form. Reload it before saving.")
            # Embeddings are restored from the stored row (or recomputed for edited text) before writing.
            graph = load_graph(db, vectors=False)
            from .corrections import fact_value, make_correction
            original_values = {fid: fact_value(fact, graph["entity"]) for fid, fact in graph["fact"].items()}
            changes, texts, removed, endpoint_moves = {}, {}, set(), []

            def touch(record_kind, row):
                token = (record_kind, row["id"])
                if token not in changes:
                    previous = db.execute("SELECT data FROM records WHERE kind=? AND id=?", token).fetchone()
                    changes[token] = json.loads(previous[0]) if previous else None
                return row

            def text(value, label, limit=10000):
                if not isinstance(value, str) or not value.strip() or len(value) > limit:
                    raise ValueError(f"{label} must be nonempty text (up to {limit} characters)")
                return value.strip()

            target_kind = "image" if kind == "crop" else kind
            if key not in graph[target_kind]:
                raise ValueError("Record no longer exists")
            target = touch(target_kind, graph[target_kind][key])
            allowed = {"entity": {"name", "aliases"}, "episode": {"description", "type", "members", "bindings"},
                       "fact": {"subject_id", "object_id", "subject_name", "object_name", "predicate",
                                "valid_time", "observed_dates"},
                       "image": {"caption"}, "crop": {"crop_id", "labels", "parent_id"}}[kind]
            if not patch or not set(patch) <= allowed:
                raise ValueError("Unsupported edit fields")
            if kind == "entity":
                if "name" in patch:
                    target["name"] = text(patch["name"], "Entity name", 500)
                    texts[(kind, key)] = target["name"]
                    for fact in graph["fact"].values():
                        if key in (fact["subject_id"], fact["object_id"]):
                            touch("fact", fact)
                if "aliases" in patch:
                    if not isinstance(patch["aliases"], list) or len(patch["aliases"]) > 100:
                        raise ValueError("Aliases must be a list of up to 100 names")
                    target["aliases"] = list(dict.fromkeys(text(v, "Alias", 500) for v in patch["aliases"]))
            elif kind == "episode":
                if "description" in patch:
                    target["description"] = text(patch["description"], "Episode description")
                    texts[(kind, key)] = target["description"]
                if "type" in patch:
                    target["type"] = text(patch["type"], "Episode type", 100)
                if "members" in patch and "bindings" in patch:
                    raise ValueError("Provide either members or bindings, not both")
                if "members" in patch:
                    members = patch["members"]
                    if not isinstance(members, list) or not members or any(not isinstance(m, str) or m not in graph["entity"] for m in members):
                        raise ValueError("Choose at least one existing entity for the hyperedge")
                    old = {b["entity_id"]: b for b in target["bindings"]}
                    target["bindings"] = [{**old.get(mid, {"role": "participant"}), "entity_id": mid} for mid in dict.fromkeys(members)]
                if "bindings" in patch:
                    bindings = patch["bindings"]
                    if not isinstance(bindings, list) or not bindings:
                        raise ValueError("Choose at least one existing entity for the hyperedge")
                    old = {b["entity_id"]: b for b in target["bindings"]}
                    updated, seen = [], set()
                    for binding in bindings:
                        if not isinstance(binding, dict) or set(binding) != {"entity_id", "role"}:
                            raise ValueError("Each member needs an entity_id and role")
                        mid = binding["entity_id"]
                        if not isinstance(mid, str) or mid not in graph["entity"] or mid in seen:
                            raise ValueError("Hyperedge members must be distinct existing entities")
                        seen.add(mid)
                        updated.append({**old.get(mid, {}), "entity_id": mid,
                                        "role": text(binding["role"], "Member role", 500)})
                    target["bindings"] = updated
            elif kind == "fact":
                old_endpoints = (target.get("subject_id"), target.get("object_id"))
                if "observed_dates" in patch:
                    dates = patch["observed_dates"]
                    evidence = target.get("evidence", [])
                    if not isinstance(dates, list) or len(dates) != len(evidence):
                        raise ValueError("Provide one observation date for each existing evidence entry")
                    from .temporal import date_bounds
                    for item, date in zip(evidence, dates):
                        date_bounds(date)
                        item["observed_date"] = date
                        if "date_precision" in item:
                            item["date_precision"] = {4: "year", 7: "month", 10: "day"}[len(date)]
                from .util import normalize, stable_id
                for field, name_field in (("subject_id", "subject_name"), ("object_id", "object_name")):
                    if name_field in patch:
                        name = text(patch[name_field], "Entity name", 500)
                        canonical = normalize(name)
                        entity = next((row for row in graph["entity"].values()
                                       if canonical in {normalize(row["name"])} |
                                       {normalize(alias) for alias in row.get("aliases", [])}), None)
                        if entity is None:
                            entity_id = stable_id("entity", canonical, "manual", key, current)
                            entity = {"id": entity_id, "name": name, "aliases": [],
                                      "source_turn_ids": [], "source_cache_ids": []}
                            graph["entity"][entity_id] = entity
                            touch("entity", entity)
                            texts[("entity", entity_id)] = name
                        target[field] = entity["id"]
                for field in ("subject_id", "object_id"):
                    if field in patch:
                        if patch[field] not in graph["entity"]:
                            raise ValueError("Fact endpoints must be existing entities")
                        target[field] = patch[field]
                if "valid_time" in patch:
                    valid = patch["valid_time"]
                    if valid is not None:
                        if not isinstance(valid, dict):
                            raise ValueError("Valid time must be an object or null")
                        from .temporal import date_bounds
                        for field in ("date", "start", "end"):
                            if valid.get(field):
                                date_bounds(valid[field])
                        if valid.get("start") and valid.get("end") and date_bounds(valid["start"])[0] > date_bounds(valid["end"])[1]:
                            raise ValueError("Validity end cannot precede start")
                    target["valid_time"] = valid
                if "predicate" in patch:
                    predicate = text(patch["predicate"], "Predicate", 500)
                    from .util import normalize, stable_id
                    relation = next((r for r in graph["relation"].values() if normalize(r["name"]) == normalize(predicate)), None)
                    if relation is None:
                        rid = stable_id("relation", normalize(predicate), None)
                        relation = {"id": rid, "name": predicate, "semantic_operators": None}
                        graph["relation"][rid] = relation
                        touch("relation", relation)
                        texts[("relation", rid)] = predicate
                    target["relation_id"], target["predicate"] = relation["id"], relation["name"]
                endpoint_moves = [(old, target.get(field))
                                  for old, field in zip(old_endpoints, ("subject_id", "object_id"))
                                  if old and old != target.get(field)]
            elif kind == "image":
                target["caption"] = text(patch.get("caption"), "Image caption")
            else:
                crop = next((c for c in target["crops"] if c["id"] == patch.get("crop_id")), None)
                if crop is None:
                    raise ValueError("Image region does not exist")
                if "labels" in patch:
                    if not isinstance(patch["labels"], list) or not patch["labels"]:
                        raise ValueError("A region needs at least one label")
                    crop["labels"] = list(dict.fromkeys(text(v, "Region label", 100) for v in patch["labels"]))
                if "parent_id" in patch:
                    crop["parent_id"] = patch["parent_id"]
                if "version" in target:
                    target["version"] += 1

            if kind == "fact" and endpoint_moves:
                # Keep a revised endpoint reachable in the episode/segment graph: bind it
                # to the episodes carrying the fact's source turn and give it provenance.
                evidence_turns = {e.get("source_turn_id") for e in target.get("evidence", [])
                                  if e.get("source_turn_id")}
                evidence_caches = {e.get("extraction_cache_id") for e in target.get("evidence", [])
                                   if e.get("extraction_cache_id")}
                for old_id, new_id in endpoint_moves:
                    new_entity = graph["entity"].get(new_id)
                    if new_entity is None:
                        continue
                    turns = sorted(set(new_entity.get("source_turn_ids") or []) | evidence_turns)
                    caches = sorted(set(new_entity.get("source_cache_ids") or []) | evidence_caches)
                    if turns != (new_entity.get("source_turn_ids") or []) or caches != (new_entity.get("source_cache_ids") or []):
                        new_entity["source_turn_ids"] = turns
                        new_entity["source_cache_ids"] = caches
                        touch("entity", new_entity)
                    for episode in graph["episode"].values():
                        bindings = episode.get("bindings") or []
                        if new_id in {b.get("entity_id") for b in bindings}:
                            continue
                        if not (set(episode.get("source_turn_ids") or []) & evidence_turns
                                or any(b.get("entity_id") == old_id for b in bindings)):
                            continue
                        role = next((b.get("role") for b in bindings if b.get("entity_id") == old_id), "participant")
                        episode["bindings"] = bindings + [{"entity_id": new_id, "role": role,
                                                          "membership_source": "correction"}]
                        touch("episode", episode)
                from .invariants import fact_supported_entity_ids
                supported = fact_supported_entity_ids(graph)
                for old_id, _new_id in endpoint_moves:
                    if old_id in supported or old_id not in graph["entity"]:
                        continue
                    for episode in list(graph["episode"].values()):
                        bindings = [b for b in episode.get("bindings", []) if b.get("entity_id") != old_id]
                        if len(bindings) != len(episode.get("bindings", [])):
                            episode["bindings"] = bindings
                            if bindings:
                                touch("episode", episode)
                            else:
                                graph["episode"].pop(episode["id"], None)
                                removed.add(("episode", episode["id"]))
                                changes.pop(("episode", episode["id"]), None)
                    for link in list(graph["alignment"].values()):
                        if link.get("entity_id") == old_id:
                            graph["alignment"].pop(link["id"], None)
                            removed.add(("alignment", link["id"]))
                            changes.pop(("alignment", link["id"]), None)
                    graph["entity"].pop(old_id, None)
                    removed.add(("entity", old_id))
                    changes.pop(("entity", old_id), None)
                    texts.pop(("entity", old_id), None)

            for record_kind, record_id in list(changes):
                row = graph[record_kind][record_id]
                if record_kind == "fact":
                    row["text"] = f"{graph['entity'][row['subject_id']]['name']} {row['predicate']} {graph['entity'][row['object_id']]['name']}"
                    if row.get("semantic_operators"):
                        row["text"] += " [semantic scope, outer to inner: " + " > ".join(row["semantic_operators"]) + "]"
                    if row["text"] != changes[(record_kind, record_id)].get("text"):
                        texts[(record_kind, record_id)] = row["text"]
                # Direct edits preserve the native record shape. Remove annotations
                # left by the earlier console implementation on edited records.
                row.pop("manual_revision", None)
            validate_graph(graph)
            from .invariants import assert_fact_backed_graph
            assert_fact_backed_graph(graph)
            if texts:
                if embed is None:
                    from .store import Store
                    from .text_embedding import TextEmbedding
                    store = Store(directory, meta(db, "scenario"))
                    space = meta(db, "text_embedding", {})
                    if not space.get("model") or not space.get("dimension"):
                        store.db.close()
                        raise ValueError("This memory uses a legacy embedding space. Reindex it before changing semantic content.")
                    encoder = TextEmbedding(self.root / "llm.json", store, space["model"], space["dimension"])
                    try:
                        if encoder.version != space.get("version"):
                            raise ValueError("Embedding configuration differs from this memory; reindex before revising")
                        vectors = encoder.text(list(texts.values())).tolist()
                    finally:
                        encoder.client.close()
                        store.db.close()
                else:
                    vectors = embed(list(texts.values()))
                if len(vectors) != len(texts):
                    raise ValueError("Embedding result is incomplete")
                for (record_kind, record_id), vector in zip(texts, vectors):
                    graph[record_kind][record_id]["vector"] = list(vector)
            revision = current + 1
            with db:
                for record_kind, record_id in removed:
                    db.execute("DELETE FROM records WHERE kind=? AND id=?", (record_kind, record_id))
                for (record_kind, record_id), before in changes.items():
                    after = graph[record_kind][record_id]
                    # Rows were loaded without embeddings: keep the stored one unless it was recomputed.
                    if record_kind in VECTOR_KINDS and "vector" not in after and before and "vector" in before:
                        after["vector"] = before["vector"]
                    put(db, record_kind, after, revision)
                    if record_kind == "image":
                        put(db, "image_cache", after, revision)
                    if record_kind == "fact":
                        revised = fact_value(after, graph["entity"])
                        if original_values[record_id] != revised:
                            correction = make_correction(
                                record_id, original_values[record_id], revised, revision, stamp(),
                                [e["source_turn_id"] for e in before.get("evidence", [])], confirmation)
                            put(db, "correction", correction, revision)
                set_meta(db, "revision", revision)
            self.update_info(identifier, status="ready")
            return {"revision": revision, "changed": len(changes) + len(removed)}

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

    def models(self, identifier=None):
        """The configured chat models (read afresh, so added or removed files appear) and, for a memory, its
        selection."""
        from .model_registry import DEFAULT_ID, DIRECTORY, available, memory_model
        models, selected = available(self.root), None
        if identifier:
            # A memory whose model file was removed or broken answers with the default one; show that.
            selected = memory_model(self.directory(identifier))
            if not any(model["id"] == selected and model["status"] == "ok" for model in models):
                selected = DEFAULT_ID
        return {"models": models, "default": DEFAULT_ID, "directory": DIRECTORY, "selected": selected}

    def select_model(self, identifier, model_id):
        from .model_registry import resolve
        directory = self.directory(identifier)
        model_id = resolve(self.root, model_id)["id"]
        self.update_info(identifier, model=model_id)
        return self.models(identifier)

    def start_job(self, identifier, action, question=None, day=None, images=(), session_id=None, model=None):
        if action not in ("replay", "ask"):
            raise ValueError("Unsupported job")
        directory = self.directory(identifier)
        if model is not None:
            from .model_registry import resolve
            model = resolve(self.root, model)["id"]   # fail now, not in the worker, for a removed model
        if action == "replay" and not (directory / "turns.json").exists():
            raise ValueError("This memory has no imported chat history to replay")
        if action == "ask" and not isinstance(question, str):
            raise ValueError("Enter a question")
        if action == "ask" and not question.strip() and not images:
            raise ValueError("Enter a question or attach an image")
        if len(images) > 8:
            raise ValueError("Attach at most 8 images")
        if action == "ask":
            dt.date.fromisoformat(day)
            if session_id is not None:
                chat_sessions.get_session(directory, session_id)
                chat_sessions.touch_session(directory, session_id, question)
        # Only the job bookkeeping is locked here: the service takes each memory's writer lock itself and
        # shares it with its background commits, so a question never waits for a memory update.
        with self.lock(self.home):
            if action == "ask" and read_json(directory / "console.json")["status"] != "ready":
                raise Conflict("Finish replay before asking this memory a question")
            for item in self.home.glob("*/job.json"):
                running = self.job(item.parent.name)
                if running and running["status"] in ("queued", "running"):
                    raise Conflict("Another memory job is using the console worker. Wait for it to finish.")
            job = {"id": uuid.uuid4().hex, "memory_id": identifier, "action": action, "status": "queued",
                   "phase": "Starting", "completed": 0, "total": read_json(directory / "console.json").get("total_turns", 0) if action == "replay" else 0,
                   "started_at": stamp(), "question": question, "date": day, "images": []}
            if session_id is not None:
                job["session_id"] = session_id
            if model is not None:
                job["model"] = model
            # Chat images become part of the memory directory, like replayed history images.
            for upload in images:
                source = Path(upload["path"]).resolve()
                if not source.is_relative_to(self.home / "incoming") or not source.is_file():
                    raise ValueError("Invalid upload location")
                with Image.open(source) as opened:
                    opened.verify()
                target = directory / "chat-images" / (uuid.uuid4().hex + source.suffix.lower())
                target.parent.mkdir(exist_ok=True)
                shutil.move(source, target)
                job["images"].append({"id": "chat_img_" + target.stem[:16], "path": str(target),
                                      "name": str(upload.get("name", ""))[:160]})
            try:
                service = self.service()
            except Exception:
                job.update(status="failed", error="Could not start the memory service. Please retry.", finished_at=stamp())
                dump(directory / "job.json", job)
                raise
            # The resident service picks queued jobs up; its PID tells whether the job can still finish.
            job.update(pid=service["pid"], phase="Waiting for the models to load" if service["status"] == "loading" else "Queued")
            dump(directory / "job.json", job)
            return job

    def service_alive(self):
        path = self.home / "service.json"
        state = read_json(path) if path.is_file() else {}
        pid = state.get("pid")
        try:
            return bool(pid and state.get("status") in ("loading", "ready")
                        and b"mira_mem.web_jobs" in Path(f"/proc/{pid}/cmdline").read_bytes())
        except OSError:
            return False

    def service(self):
        """State of the resident model service (mira_mem.web_jobs), started if it is not running."""
        path = self.home / "service.json"
        if self.service_alive():
            return read_json(path)
        # The project's own environment, whichever interpreter (a staging copy, a tool) asked for the service.
        python = self.root / ".venv/bin/python"
        with (self.home / "service.log").open("ab") as log:
            process = subprocess.Popen([str(python) if python.is_file() else sys.executable, "-m", "mira_mem.web_jobs", str(self.root), str(self.home)],
                stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True,
                cwd=self.root, env={**os.environ, "PYTHONPATH": str(self.root / "src"), "PYTHONUNBUFFERED": "1"})
        for _ in range(100):                    # the service publishes its state before loading models
            time.sleep(0.05)
            state = read_json(path) if path.is_file() else {}
            if state.get("pid") == process.pid:
                return state
        return {"pid": process.pid, "status": "loading"}


def main():
    root = Path(__file__).resolve().parents[2]
    repo = Repository(root)
    try:
        request = json.load(sys.stdin)
        op = request.get("op")
        identifier = request.get("memory_id")
        if op == "list":
            from .demo import demo_list
            result = demo_list(repo)
        elif op in ("demo", "demo-open"):
            from .demo import demo_memories
            if op == "demo-open":
                from .demo import ARCHIVE_NAME
                if str(request.get("archive_name", "")).casefold() != ARCHIVE_NAME.casefold():
                    raise ValueError("Select the prepared Baking demo ZIP")
            from .demo import open_demo
            if op == "demo-open":
                model = request.get("model")
                if model is not None:
                    from .model_registry import resolve
                    model = resolve(root, model)["id"]      # checked before any copy is made
                result = open_demo(root)
                if model is not None:
                    repo.update_info(result["mira"]["id"], model=model)
                    result["mira"]["model"] = model
            else:
                result = demo_memories(root)
        elif op == "sessions":
            result = repo.sessions(identifier)
        elif op == "session-history":
            result = repo.session_history(identifier, request.get("session_id"))
        elif op == "session-select":
            result = repo.select_session(identifier, request.get("session_id"))
        elif op == "session-create":
            result = repo.create_session(identifier, request.get("title"))
        elif op == "session-title":
            result = repo.title_session(identifier, request.get("session_id"))
        elif op == "insights":
            from .insights import read_insights
            result = read_insights(repo, identifier)
        elif op == "insights-refresh":
            from .insights import refresh_insights
            result = refresh_insights(repo, identifier)
        elif op == "todo-update":
            from .insights import update_todo
            result = update_todo(repo, identifier, request.get("todo_id"), request.get("status"))
        elif op == "schedule-update":
            from .insights import update_schedule
            result = update_schedule(repo, identifier, request.get("schedule_id"), request.get("status"))
        elif op == "schedule-resolve":
            from .insights import resolve_schedule_conflict
            result = resolve_schedule_conflict(repo, identifier, request.get("update_id"),
                                               request.get("option_id"), date=request.get("date"))
        elif op == "knowledge-update":
            from .insights import resolve_knowledge_update
            result = resolve_knowledge_update(repo, identifier, request.get("update_id"),
                                              request.get("resolution"), request.get("option_id"),
                                              request.get("custom"))
        elif op in ("import-memory", "import-history"):
            path = Path(request["path"]).resolve()
            if not path.is_relative_to(repo.home / "incoming"):
                raise ValueError("Invalid upload location")
            result = repo.import_memory(path, request["name"]) if op == "import-memory" else repo.import_history(path, request["name"], request.get("date"), request.get("group"))
        elif op == "graph":
            result = repo.graph(identifier)
        elif op == "record":
            result = repo.detail(identifier, request["kind"], request["id"])
        elif op == "revise":
            result = repo.revise(identifier, request["kind"], request["id"], request["patch"], request["revision"])
        elif op == "export":
            result = repo.export(identifier)
        elif op == "asset":
            result = repo.asset(identifier, request["image_id"], request.get("crop_id"))
        elif op == "job":
            result = repo.job(identifier)
        elif op == "search":
            from .search import search_memory
            image_path = request.get("image_path")
            if image_path:
                source = Path(image_path).resolve()
                if not source.is_relative_to(repo.home / "incoming") or not source.is_file():
                    raise ValueError("Invalid search image")
                image_path = str(source)
            result = search_memory(repo, identifier, request.get("mode"), request.get("query") or request.get("q"),
                                   request.get("scope") or "both", image_path)
        elif op == "service":
            from mira_mem.web_prepare import readiness
            result = readiness(repo, identifier, repo.service())
        elif op == "info":
            result = repo.info(identifier)
        elif op == "models":
            result = repo.models(identifier or None)
        elif op == "model-select":
            result = repo.select_model(identifier, request.get("model"))
        elif op in ("replay", "ask"):
            images = request.get("images") or []
            for upload in images:
                if not Path(upload["path"]).resolve().is_relative_to(repo.home / "incoming"):
                    raise ValueError("Invalid upload location")
            result = repo.start_job(identifier, op, request.get("question"), request.get("date"), images, request.get("session_id"),
                                    request.get("model") or None)
        else:
            raise ValueError("Unsupported memory operation")
        print(encode({"ok": True, "data": result}))
    except Exception as error:
        status = 409 if isinstance(error, Conflict) else 422 if isinstance(error, (ValueError, KeyError, sqlite3.Error, zipfile.BadZipFile)) else 500
        print(encode({"ok": False, "error": str(error)[:1000], "status": status}))


if __name__ == "__main__":
    main()

