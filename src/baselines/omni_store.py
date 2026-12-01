"""Model-free file operations for Omni-SimpleMem's native storage format.

The shared BaselineRepository owns lifecycle, imports, jobs and services. This
extension only understands Omni units, graphs, cold-storage pointers and ZIPs.
"""
import collections
import json
import mimetypes
from pathlib import Path
import re
import shutil
import uuid
import zipfile

from mira_mem.web_memory import Conflict, encode, read_json, safe_extract, stamp

IMAGE_TYPES = (".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp")
DIMS = {"text": 1024, "visual": 512}


def records(path, key):
    """Records of the JSON-lines files at path (a file or a directory of them); a later line replaces an earlier one
    with the same key."""
    path = Path(path)
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path] if path.is_file() else []
    rows = {}
    for file in files:
        with file.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    rows[row[key]] = row
    return list(rows.values())


def units_of(memory):
    return sorted(records(Path(memory) / "index/mau_store", "id"), key=lambda u: (u.get("timestamp") or 0, u["id"]))


def heads(path, key, also=None):
    """{key value: also value} of the records at path, read from the start of each line: a unit's embedding, which
    makes up most of its line, is never parsed. A line whose start does not match is parsed in full."""
    path = Path(path)
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path] if path.is_file() else []
    pattern = re.compile(rf'"{key}": "([^"]+)"' + (rf'.*?"{also}": "([^"]+)"' if also else ""))
    out = {}
    for file in files:
        with file.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                match = pattern.search(line, 0, 600)
                if match:
                    out[match.group(1)] = match.group(2) if also else None
                else:
                    row = json.loads(line)
                    out[row[key]] = row.get(also) if also else None
    return out


def tags_of(unit):
    names = {"session_id": "session", "timestamp": "date", "dialogue_id": "turn", "image_id": "image"}
    out = {}
    for tag in (unit.get("metadata") or {}).get("tags") or []:
        key, _, value = str(tag).partition(":")
        out[names.get(key, key)] = value
    return out


def localize(memory, rebase):
    """Rewrites every raw pointer of a memory's units through rebase(pointer) (None drops it)."""
    for path in sorted((Path(memory) / "index/mau_store").glob("*.jsonl")):
        lines = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("raw_pointer"):
                    row["raw_pointer"] = rebase(row["raw_pointer"])
                line = json.dumps(row, ensure_ascii=False)
            lines.append(line)
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
        temporary.replace(path)


def cold_part(pointer):
    """The part of a raw pointer inside its memory's cold storage, e.g. cold_storage/2026/10/20/visual/D1/x.jpg."""
    pointer = str(pointer).replace("\\", "/")
    at = pointer.find("cold_storage/")
    if at < 0:
        raise ValueError("A unit's raw data is outside its memory's cold storage")
    return pointer[at:]


def memory_counts(memory):
    memory = Path(memory)
    modality = collections.Counter(heads(memory / "index/mau_store", "id", "modality_type").values())
    graph = memory / "index/knowledge_graph"
    return {"unit": sum(modality.values()), "text": modality.get("text", 0), "visual": modality.get("visual", 0),
            "event": len(heads(memory / "index/events", "event_id")),
            "entity": len(heads(graph / "entities.jsonl", "entity_id")),
            "relation": len(heads(graph / "relations.jsonl", "relation_id"))}


class Files:
    def __init__(self, repo):
        self.repo = repo
        self.root, self.home = repo.root, repo.home

    def enrich_info(self, identifier, info):
        # Older console manifests have no persisted counts. Read their native
        # files until the shared worker writes counts after an ingestion.
        if not info.get("counts"):
            info["counts"] = self.counts(self.repo.directory(identifier) / "memory")
        info.setdefault("dims", DIMS)
        return info

    def asset_path(self, identifier, path):
        directory = self.repo.directory(identifier)
        target = (directory / str(path)).resolve()
        allowed = (directory / "memory" / "cold_storage").resolve()
        if not target.is_relative_to(allowed) or not target.is_relative_to(directory) or target.suffix.lower() not in IMAGE_TYPES or not target.is_file():
            raise ValueError("This image is unavailable")
        return {"path": str(target), "type": mimetypes.guess_type(target.name)[0] or "application/octet-stream"}

    def counts(self, memory):
        return memory_counts(memory)

    def structure(self, identifier):
        """Everything the console shows of a memory: its units, events, knowledge graph and index sizes."""
        directory = self.repo.directory(identifier)
        memory, info = directory / "memory", self.repo.info(identifier)
        events = sorted(records(memory / "index/events", "event_id"), key=lambda e: (e.get("time_start") or 0, e["event_id"]))
        event_of = {child: e["event_id"] for e in events for child in e.get("children_mau_ids") or []}
        dims = {**DIMS, **info.get("dims", {})}
        units = []
        for n, unit in enumerate(units_of(memory), 1):
            details = unit.get("details") if isinstance(unit.get("details"), dict) else {}
            modality = unit.get("modality_type", "text")
            units.append({"id": unit["id"], "n": n, "modality": modality, "summary": unit.get("summary") or "",
                          "text": details.get("full_text") or details.get("text") or "", "tags": tags_of(unit),
                          "tier": unit.get("storage_tier") or "HOT", "status": unit.get("status") or "ACTIVE",
                          "raw": bool(unit.get("raw_pointer")), "event": event_of.get(unit["id"]),
                          "trigger": ((unit.get("metadata") or {}).get("quality") or {}).get("trigger_score", 0),
                          "dim": dims["visual" if modality == "visual" else "text"]})
        graph = memory / "index/knowledge_graph"
        entities = [{"id": e["entity_id"], "name": e.get("name", ""), "type": e.get("entity_type") or "CONCEPT",
                     "sources": e.get("source_mau_ids") or [], "aliases": e.get("aliases") or []}
                    for e in records(graph / "entities.jsonl", "entity_id")]
        relations = [{"id": r["relation_id"], "subject": r["subject_id"], "predicate": r.get("predicate", ""), "object": r["object_id"],
                      "sources": r.get("source_mau_ids") or []} for r in records(graph / "relations.jsonl", "relation_id")]
        vectors = {}
        for kind in ("text", "visual"):
            mapping = memory / f"index/vectors/{kind}/id_mapping.json"
            vectors[kind] = len(read_json(mapping)) if mapping.is_file() else 0
        modality = collections.Counter(u["modality"] for u in units)
        return {"memory": info,
                "scenario": {"id": identifier, "name": info["name"], "user": info.get("user"), "turns": modality.get("text", 0)},
                "stats": {"units": len(units), "by_modality": dict(modality), "events": len(events),
                          "text_vectors": vectors["text"], "visual_vectors": vectors["visual"],
                          "text_dim": dims["text"], "visual_dim": dims["visual"], "bm25_docs": len(units),
                          "entities": len(entities), "relations": len(relations)},
                "units": units,
                "events": [{"id": e["event_id"], "summary": e.get("event_summary") or "", "start": e.get("time_start"),
                            "end": e.get("time_end"), "level": e.get("level", 1), "children": e.get("children_mau_ids") or []}
                           for e in events],
                "entities": entities, "relations": relations}

    def asset(self, identifier, unit_id):
        directory = self.repo.directory(identifier)
        unit = next((u for u in units_of(directory / "memory") if u["id"] == unit_id), None)
        if not unit or not unit.get("raw_pointer"):
            raise ValueError("This memory unit has no stored image")
        path = Path(unit["raw_pointer"])
        path = (path if path.is_absolute() else self.root / path).resolve()
        if not path.is_relative_to(directory.resolve()) or path.suffix.lower() not in IMAGE_TYPES or not path.is_file():
            raise ValueError("The image of this memory unit is unavailable")
        return {"path": str(path), "type": mimetypes.guess_type(path.name)[0] or "application/octet-stream"}

    def adopt(self, source, name, user=None, origin="file", run=None):
        """A new memory holding a copy of the Omni-SimpleMem data directory source, its raw pointers made absolute."""
        source = Path(source).resolve()
        if not (source / "index/mau_store").is_dir():
            raise ValueError("This is not an Omni-SimpleMem memory: index/mau_store is missing")
        identifier, directory = self.repo.create(name, origin, user=user, **({"run": str(run)} if run else {}))
        try:
            memory = directory / "memory"
            shutil.copytree(source, memory, ignore=shutil.ignore_patterns("*.lock", "*.tmp"))

            def rebase(pointer):
                target = (memory / cold_part(pointer)).resolve()
                if not target.is_relative_to(memory.resolve()) or not target.is_file():
                    raise ValueError("A unit's image is missing from the memory's cold storage")
                return str(target)

            localize(memory, rebase)
            self.counts(memory)                 # every record file parses
            self.repo.update_info(identifier, status="ready", dims=DIMS)
            return self.repo.info(identifier)
        except Exception:
            shutil.rmtree(directory)            # only this newly allocated directory can be removed
            raise

    def import_memory(self, path, name):
        path = Path(path)
        if path.suffix.lower() != ".zip":
            raise ValueError("Choose a ZIP of an Omni-SimpleMem memory folder")
        bundle = self.home / "incoming" / ("bundle-" + uuid.uuid4().hex)
        try:
            safe_extract(path, bundle)
            found = [p.parent.parent for p in bundle.rglob("mau_store") if p.is_dir() and p.parent.name == "index"]
            if len(found) != 1:
                raise ValueError("The ZIP must contain exactly one Omni-SimpleMem memory folder (with index/mau_store)")
            manifest = found[0] / "console-export.json"
            user = read_json(manifest).get("user") if manifest.is_file() else None
            return self.adopt(found[0], name, user, origin="file")
        finally:
            shutil.rmtree(bundle, ignore_errors=True)

    def export(self, identifier):
        """A ZIP of the memory folder whose raw pointers are relative to it, importable by any console."""
        directory = self.repo.directory(identifier)
        with self.repo.lock(directory):
            info, memory = read_json(directory / "console.json"), directory / "memory"
            if info["status"] != "ready":
                raise Conflict("Finish ingesting the chat history before exporting this memory")
            target = directory / "exports" / uuid.uuid4().hex / "memory.omni.zip"
            target.parent.mkdir(parents=True)
            with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
                for file in sorted(memory.rglob("*")):
                    if not file.is_file() or file.suffix in (".lock", ".tmp"):
                        continue
                    name = "memory/" + file.relative_to(memory).as_posix()
                    if file.parent.name == "mau_store" and file.suffix == ".jsonl":
                        rows = [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines() if line.strip()]
                        for row in rows:
                            if row.get("raw_pointer"):
                                row["raw_pointer"] = cold_part(row["raw_pointer"])
                        archive.writestr(name, "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n")
                    else:
                        archive.write(file, name)
                archive.writestr("memory/console-export.json", encode({"format": "omni-simplemem-console-v1", "name": info["name"],
                                                                       "user": info.get("user"), "exported_at": stamp()}))
            return {"path": str(target), "filename": "memory.omni.zip"}
