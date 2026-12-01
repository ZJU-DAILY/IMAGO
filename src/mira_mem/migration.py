"""Explicit migration into a fresh store; source graph and prior experiment stay intact."""
import sqlite3
from pathlib import Path
from .context import message_text
from .speakers import dialogue_message


def check_text_space(store, encoder):
    expected = {"version": encoder.version, "dimension": encoder.dim, "model": encoder.model}
    current = store.meta("text_embedding")
    if current != expected and any(store.all(k) for k in ("entity", "fact", "episode")):
        raise ValueError("Memory text vectors use a different/legacy encoder. Use reindex into a fresh output.")
    store.set_meta("text_embedding", expected)


def clone_store(source, destination):
    source = Path(source).resolve()
    if destination.all("turn") or any(destination.all(k) for k in ("entity", "fact", "image")):
        raise ValueError("Migration destination must be empty")
    if source == destination.directory.resolve():
        raise ValueError("Migration source and destination must differ")
    db = sqlite3.connect(f"file:{source / 'memory.sqlite3'}?mode=ro", uri=True)
    try:
        db.backup(destination.db)
    finally:
        db.close()
    if destination.meta("scenario") != destination.scenario:
        raise ValueError("Migration scenario does not match the source")
    if destination.pending():
        raise ValueError("Finish the source pending cache before migration")
    return source


def reindex(store, text_encoder, clip_encoder, settings, source):
    fields = {"entity": "name", "relation": "name", "fact": "text", "episode": "description"}
    rows = [(kind, row, row[field]) for kind, field in fields.items() for row in store.all(kind)]
    vectors = text_encoder.text([text for _, _, text in rows])
    images = store.all("image")
    for image in images:
        image["vector"] = clip_encoder.image([image["path"]])[0].tolist()
        for crop in image["crops"]:
            crop["vector"] = clip_encoder.image([crop["path"]])[0].tolist()
    # Prewarm the text-only sending-message view. No image caption is indexed.
    sending = []
    for image in images:
        turn = store.get("turn", image["turn_id"])
        if turn and turn.get(image["role"], "").strip():
            sending.append(message_text(dialogue_message(turn, image["role"]), []))
    text_encoder.text(sending)
    revision = store.revision + 1
    with store.transaction():
        for (kind, row, _), vector in zip(rows, vectors):
            row["vector"] = vector.tolist()
            store.put(kind, row["id"], row, revision=revision, commit=False)
        for row in images:
            store.put("image", row["id"], row, revision=revision, commit=False)
            store.put("image_cache", row["id"], row, commit=False)
        # Old held-out query vectors are also CLIP features, recomputed lazily on use.
        store.db.execute("DELETE FROM records WHERE kind='query_image'")
        store.set_meta("text_embedding", {"version": text_encoder.version, "dimension": text_encoder.dim,
                                          "model": text_encoder.model}, commit=False)
        store.set_meta("settings", settings.to_dict(), commit=False)
        store.set_meta("revision", revision, commit=False)
        report = {"source": str(source), "text_vectors": len(rows), "images": len(images),
                  "crops": sum(len(i["crops"]) for i in images), "revision": revision,
                  "graph_structure_preserved": True, "fact_vectors": "complete fact sentences"}
        store.set_meta("embedding_migration", report, commit=False)
    return report
