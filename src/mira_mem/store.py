"""Immutable traces, resumable cache and atomic graph revisions in SQLite."""
import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from .util import canonical_json, loads_without_vector

GRAPH_KINDS = ("entity", "relation", "fact", "episode", "image", "alignment", "decision")
# Kinds whose rows carry a top-level embedding; a published row of these kinds must keep it.
VECTOR_KINDS = ("entity", "relation", "fact", "episode")


class Store:
    def __init__(self, directory: Path, scenario: str):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.directory / "memory.sqlite3")
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS records(kind TEXT, id TEXT, data TEXT NOT NULL,
          revision INTEGER NOT NULL DEFAULT 0, PRIMARY KEY(kind,id));
        CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY, data TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS vectors(key TEXT PRIMARY KEY, data BLOB NOT NULL);
        CREATE TABLE IF NOT EXISTS calls(id INTEGER PRIMARY KEY, data TEXT NOT NULL);
        """)
        self.db.commit()
        previous = self.meta("scenario")
        if previous is not None and previous != scenario:
            raise ValueError("Different scenarios must have separate stores")
        self.set_meta("scenario", scenario)
        self.scenario = scenario

    @contextmanager
    def transaction(self):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise

    def meta(self, key, default=None):
        row = self.db.execute("SELECT data FROM metadata WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def set_meta(self, key, value, commit=True):
        self.db.execute("INSERT OR REPLACE INTO metadata VALUES (?,?)", (key, canonical_json(value)))
        if commit:
            self.db.commit()

    @property
    def revision(self):
        return self.meta("revision", 0)

    def get(self, kind, key):
        row = self.db.execute("SELECT data FROM records WHERE kind=? AND id=?", (kind, key)).fetchone()
        return json.loads(row[0]) if row else None

    def all(self, kind):
        return [json.loads(r[0]) for r in self.db.execute(
            "SELECT data FROM records WHERE kind=? ORDER BY rowid", (kind,))]

    def put(self, kind, key, data, revision=0, commit=True, immutable=False):
        encoded = canonical_json(data)
        if immutable:
            old = self.get(kind, key)
            if old is not None:
                if canonical_json(old) != encoded:
                    raise ValueError(f"Attempt to rewrite immutable {kind} {key}")
                return
        # The upsert only rewrites a changed row, so mutable writes need no read first.
        self.db.execute("""INSERT INTO records VALUES (?,?,?,?)
          ON CONFLICT(kind,id) DO UPDATE SET data=excluded.data,revision=excluded.revision
          WHERE records.data != excluded.data""", (kind, key, encoded, revision))
        if commit:
            self.db.commit()

    def graph(self, without_vectors=(), skip=()):
        """All graph records. Kinds in without_vectors are read without their top-level `vector`,
        whose float list is never decoded (a 1024/4096-float JSON list dominates each row).
        Such rows must not be written back unless their vector is restored or recomputed.
        Kinds in skip are returned empty, for callers that load the rows they need themselves."""
        result = {}
        for kind in GRAPH_KINDS:
            if kind in skip:
                result[kind] = {}
                continue
            decode = loads_without_vector if kind in without_vectors else json.loads
            result[kind] = {x["id"]: x for x in (decode(r[0]) for r in self.db.execute(
                "SELECT data FROM records WHERE kind=? ORDER BY rowid", (kind,)))}
        return result

    def graph_changes(self, after_revision):
        marks = ",".join("?" for _ in GRAPH_KINDS)
        rows = self.db.execute(f"SELECT kind,id,data FROM records WHERE revision>? AND kind IN ({marks})",
                               (after_revision, *GRAPH_KINDS))
        return [(kind, key, json.loads(data)) for kind, key, data in rows]

    def pending(self):
        return [self.get("turn", tid) for tid in self.meta("pending", [])]

    def append_turn(self, turn, trace):
        with self.transaction():
            self.put("turn", turn["id"], turn, commit=False, immutable=True)
            self.put("trace", turn["id"], trace, commit=False, immutable=True)
            pending = self.meta("pending", [])
            if turn["id"] not in pending:
                pending.append(turn["id"])
            self.set_meta("pending", pending, commit=False)

    def commit_graph(self, graph, cache_id, turns, manifest, changed=None):
        """Publish one revision atomically. With `changed` ({kind: IDs}), only those rows are
        written; otherwise every row is (unchanged rows keep their revision either way)."""
        if self.get("commit", cache_id):
            return self.get("commit", cache_id)
        if changed is None:
            rows = [(kind, key, row) for kind, items in graph.items() for key, row in items.items()]
        else:
            # Only callers that track changes load rows via graph(without_vectors=...); such a row
            # has no `vector` key at all and must have received a fresh one before publishing.
            rows = [(kind, key, graph[kind][key]) for kind in GRAPH_KINDS for key in sorted(changed.get(kind, ()))]
            for kind, key, row in rows:
                if kind in VECTOR_KINDS and "vector" not in row:
                    raise ValueError(f"Refusing to publish {kind} {key} without its vector")
        revision = self.revision + 1
        manifest = {**manifest, "id": cache_id, "parent_revision": self.revision, "revision": revision,
                    "turn_ids": [t["id"] for t in turns], "committed_at": time.time()}
        with self.transaction():
            for kind, key, row in rows:
                self.put(kind, key, row, revision=revision, commit=False)
            self.put("commit", cache_id, manifest, revision, commit=False, immutable=True)
            done = set(manifest["turn_ids"])
            self.set_meta("pending", [x for x in self.meta("pending", []) if x not in done], commit=False)
            self.set_meta("revision", revision, commit=False)
        return manifest

    def vector(self, key):
        import numpy as np
        row = self.db.execute("SELECT data FROM vectors WHERE key=?", (key,)).fetchone()
        return np.frombuffer(row[0], dtype=np.float32).copy() if row else None

    def save_vector(self, key, vector):
        import numpy as np
        self.db.execute("INSERT OR IGNORE INTO vectors VALUES (?,?)",
                        (key, np.asarray(vector, dtype=np.float32).tobytes()))
        self.db.commit()

    def log_call(self, data):
        self.db.execute("INSERT INTO calls(data) VALUES (?)", (canonical_json(data),))
        self.db.commit()

    def call_log(self):
        return [json.loads(r[0]) for r in self.db.execute("SELECT data FROM calls ORDER BY id")]

