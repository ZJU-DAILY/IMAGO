"""Read-only memory search: BM25 over graph text and LongCLIP over MGIDT vectors.

Text search runs in the lightweight bridge process. Visual search is handed to
the resident model service through small request/result files so the already
loaded LongCLIP weights and the GPU lock are reused.
"""
import contextlib
import json
import math
import re
import sqlite3
import time
import unicodedata
import uuid
from collections import Counter
from pathlib import Path

import numpy as np

MAX_RESULTS = 200
VISUAL_TIMEOUT = 60
REQUEST_DIR = "search/requests"
RESULT_DIR = "search/results"
SCOPES = {"regions", "images", "both"}
TEXT_MODES = {"episodes": "episode", "entities": "entity", "facts": "fact"}


def _connect(path, readonly=True):
    db = sqlite3.connect(Path(path).as_uri() + ("?mode=ro" if readonly else "?mode=rw"), uri=True, timeout=20)
    if readonly:
        db.execute("PRAGMA query_only=ON")
    return db


def _load_graph(directory):
    """Text search reads names, descriptions and fact text only: embeddings are never decoded."""
    from .util import loads_without_vector
    with contextlib.closing(_connect(Path(directory) / "memory.sqlite3")) as db:
        return {kind: [loads_without_vector(row[0]) for row in db.execute(
            "SELECT data FROM records WHERE kind=? ORDER BY rowid", (kind,))]
            for kind in ("entity", "episode", "fact", "alignment")}


def _tokens(value):
    value = unicodedata.normalize("NFKC", str(value or "")).casefold()
    return re.findall(r"\w+", value)


def _bm25(documents, query):
    """A compact BM25 over in-memory documents; the demo graph is small enough to rebuild per query."""
    docs = [_tokens(document) for document in documents]
    terms = _tokens(query)
    if not docs or not terms:
        return []
    n = len(docs)
    avgdl = sum(len(doc) for doc in docs) / n or 1.0
    freqs = [Counter(doc) for doc in docs]
    df = Counter(term for doc in freqs for term in doc)
    scores = []
    for index, counts in enumerate(freqs):
        score = 0.0
        length = sum(counts.values())
        for term in terms:
            frequency = counts.get(term, 0)
            if not frequency:
                continue
            idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
            score += idf * frequency * 2.5 / (frequency + 1.5 * (0.25 + 0.75 * length / avgdl))
        if score > 0:
            scores.append((score, index))
    scores.sort(key=lambda item: (-item[0], item[1]))
    return scores


def _entity_names(graph):
    return {row["id"]: row.get("name") or row.get("id") for row in graph["entity"]}


def _episode_title(row):
    return str(row.get("description") or "Untitled episode").strip()


def _episode_doc(row, names):
    members = " ".join(str(names.get(binding.get("entity_id"), "")) for binding in row.get("bindings", []))
    return " ".join((_episode_title(row), str(row.get("type") or ""), members))


def _fact_doc(row):
    return " ".join((str(row.get("text") or ""), str(row.get("predicate") or "")))


def search_text(directory, mode, query):
    graph = _load_graph(directory)
    names = _entity_names(graph)
    visual = {}
    for link in graph["alignment"]:
        visual.setdefault(link.get("entity_id"), (link.get("image_id"), link.get("crop_id")))
    if mode == "episodes":
        rows = graph["episode"]
        docs = [_episode_doc(row, names) for row in rows]
    elif mode == "entities":
        rows = graph["entity"]
        docs = [" ".join([str(row.get("name") or "")] + list(row.get("aliases") or [])) for row in rows]
    elif mode == "facts":
        rows = graph["fact"]
        docs = [_fact_doc(row) for row in rows]
    else:
        raise ValueError("Unknown search mode")
    ranked = _bm25(docs, query)[:MAX_RESULTS]
    results = []
    for score, index in ranked:
        row = rows[index]
        if mode == "episodes":
            members = [names.get(binding.get("entity_id"), "") for binding in row.get("bindings", [])]
            members = [name for name in members if name]
            results.append({"kind": "episode", "id": row["id"], "title": _episode_title(row),
                            "subtitle": " · ".join([str(row.get("type") or "episode")] + members[:5]),
                            "score": round(score, 4)})
        elif mode == "entities":
            aliases = [str(alias) for alias in row.get("aliases") or [] if str(alias).strip()]
            reference = visual.get(row["id"])
            results.append({"kind": "entity", "id": row["id"], "title": str(row.get("name") or row["id"]),
                            "subtitle": "Aliases: " + ", ".join(aliases[:6]) if aliases else "Entity",
                            "image_id": reference[0] if reference else None,
                            "crop_id": reference[1] if reference else None,
                            "score": round(score, 4)})
        else:
            valid = row.get("valid_time") or {}
            when = valid.get("date") or valid.get("start") or valid.get("end") or ""
            results.append({"kind": "fact", "id": row["id"], "title": str(row.get("text") or ""),
                            "subtitle": " · ".join(part for part in (str(row.get("predicate") or ""), str(when)) if part),
                            "score": round(score, 4)})
    if mode == "entities":
        results.sort(key=lambda item: (item.get("image_id") is None, -item["score"]))
    return results


def _dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def request_visual_search(repo, identifier, query, scope, image_path=None):
    """Ask the resident model service for a visual ranking and wait for its result."""
    if scope not in SCOPES:
        raise ValueError("Image search scope must be regions, images, or both")
    if not query.strip() and not image_path:
        raise ValueError("Enter text or paste an image to search")
    if not repo.service_alive():
        repo.service()
    request_id = uuid.uuid4().hex
    request_path = repo.home / REQUEST_DIR / (request_id + ".json")
    result_path = repo.home / RESULT_DIR / (request_id + ".json")
    _dump(request_path, {"id": request_id, "memory_id": identifier, "query": query,
                         "scope": scope, "image_path": image_path, "created_at": time.time()})
    deadline = time.monotonic() + VISUAL_TIMEOUT
    try:
        while time.monotonic() < deadline:
            if result_path.is_file():
                try:
                    result = _read(result_path)
                except (OSError, ValueError):
                    time.sleep(0.05)
                    continue
                if not result.get("ok"):
                    raise RuntimeError(str(result.get("error") or "Visual search failed"))
                return result["data"]
            if not repo.service_alive():
                raise RuntimeError("The visual search service stopped before answering")
            time.sleep(0.1)
        raise RuntimeError("Visual search timed out. Try again in a moment.")
    finally:
        request_path.unlink(missing_ok=True)
        result_path.unlink(missing_ok=True)


def search_memory(repo, identifier, mode, query, scope="both", image_path=None):
    query = str(query or "").strip()[:2000]
    if mode in TEXT_MODES:
        results = search_text(repo.directory(identifier), mode, query)
        return {"mode": mode, "query": query, "scope": None, "total": len(results), "results": results}
    if mode != "images":
        raise ValueError("Unknown search mode")
    data = request_visual_search(repo, identifier, query, scope, image_path)
    return {"mode": mode, "query": query, "scope": scope, "total": data["total"], "results": data["results"]}


def _load_images(directory):
    with contextlib.closing(_connect(Path(directory) / "memory.sqlite3")) as db:
        images = [json.loads(row[0]) for row in db.execute(
            "SELECT data FROM records WHERE kind='image' ORDER BY rowid")]
        turns = {row["id"]: row for row in (json.loads(value[0]) for value in db.execute(
            "SELECT data FROM records WHERE kind='turn'"))}
    return images, turns


def _candidates(images, turns, scope):
    rows = []
    for image in images:
        date = (turns.get(image.get("turn_id")) or {}).get("date")
        if scope in ("images", "both") and image.get("vector"):
            rows.append({"kind": "image", "image_id": image["id"], "crop_id": None,
                         "vector": image["vector"], "caption": image.get("caption") or "",
                         "labels": [], "turn_id": image.get("turn_id"), "date": date,
                         "role": image.get("role"), "id": image["id"]})
        if scope in ("regions", "both"):
            for crop in image.get("crops", []):
                if not crop.get("vector"):
                    continue
                rows.append({"kind": "region", "image_id": image["id"], "crop_id": crop["id"],
                             "vector": crop["vector"], "caption": image.get("caption") or "",
                             "labels": list(crop.get("labels") or []), "turn_id": image.get("turn_id"),
                             "date": date, "role": image.get("role"),
                             "id": image["id"] + ":" + crop["id"]})
    return rows


def _query_vector(models, directory, query, image_path):
    from .store import Store
    store = Store(Path(directory) / "search-cache", "visual-search")
    clip = models.clip
    try:
        with models.lock:
            previous = clip.store
            clip.store = store
            try:
                if image_path:
                    vector = clip.image([str(image_path)])[0]
                else:
                    vector = clip.text([query])[0]
            finally:
                clip.store = previous
    finally:
        store.db.close()
    vector = np.asarray(vector, dtype=np.float32)
    vector /= max(float(np.linalg.norm(vector)), 1e-12)
    return vector


def visual_search(repo, models, identifier, query, scope, image_path=None):
    directory = repo.directory(identifier)
    query = str(query or "").strip()[:2000]
    if scope not in SCOPES:
        raise ValueError("Image search scope must be regions, images, or both")
    if image_path:
        source = Path(image_path).resolve()
        if not source.is_relative_to(repo.home / "incoming") or not source.is_file():
            raise ValueError("Invalid search image")
        image_path = str(source)
    images, turns = _load_images(directory)
    rows = _candidates(images, turns, scope)
    if not rows:
        return {"total": 0, "results": [], "scope": scope}
    vector = _query_vector(models, directory, query, image_path)
    scored = []
    for row in rows:
        candidate = np.asarray(row["vector"], dtype=np.float32)
        if candidate.shape != vector.shape:
            continue
        candidate /= max(float(np.linalg.norm(candidate)), 1e-12)
        scored.append((float(np.dot(vector, candidate)), row))
    scored.sort(key=lambda item: (-item[0], item[1]["id"]))
    results = []
    for score, row in scored[:MAX_RESULTS]:
        labels = [str(label) for label in row["labels"] if str(label).strip()]
        title = row["caption"] if row["kind"] == "image" else (", ".join(labels) or "Image region")
        subtitle = " · ".join(part for part in (row["date"], row["role"], row["caption"] if row["kind"] == "region" else "") if part)
        results.append({"kind": row["kind"], "id": row["id"], "image_id": row["image_id"],
                        "crop_id": row["crop_id"], "title": title, "subtitle": subtitle,
                        "score": round(score, 4), "turn_id": row["turn_id"], "date": row["date"],
                        "labels": labels})
    return {"total": len(results), "results": results, "scope": scope}


def process_search_requests(repo, models):
    """Called by the resident service loop; answers one queued visual query per idle turn."""
    requests = repo.home / REQUEST_DIR
    results = repo.home / RESULT_DIR
    if not requests.is_dir():
        return
    for path in sorted(requests.glob("*.json")):
        try:
            request = _read(path)
            identifier = request["memory_id"]
            data = visual_search(repo, models, identifier, str(request.get("query") or ""),
                                 str(request.get("scope") or "both"), request.get("image_path"))
            response = {"ok": True, "data": data}
        except Exception as error:
            response = {"ok": False, "error": str(error)[:500]}
        _dump(results / path.name, response)
        path.unlink(missing_ok=True)
