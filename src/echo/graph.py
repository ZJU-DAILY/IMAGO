"""MIRA memory records -> the graph ECHO searches.

Node order: entities, then episodes, then one node per interaction segment (a construction commit, i.e.
the turns flushed together) in revision order. Edges are undirected: facts between entities, and every
episode or segment node linked to its member entities (star expansion, no cliques). Both dialogue
speakers and pronoun/placeholder entities stay isolated nodes: they occur in almost every segment and
would join unrelated topics; they are never seeds either.
"""
import collections
import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

PLACEHOLDERS = {"it", "its", "it's", "that", "this", "these", "those", "they", "them", "we", "us", "you", "i", "me",
                "he", "she", "him", "her", "one", "this one", "that one", "something", "someone", "everything",
                "anything", "user", "null", "none", "here", "there"}
RECORD_KINDS = ("entity", "fact", "episode", "image", "alignment", "turn", "commit")


def read_memory(path):
    """Records of a finished memory. Read-only (immutable=1), so the store must not be written meanwhile."""
    wal = Path(f"{path}-wal")
    if wal.exists() and wal.stat().st_size:
        raise ValueError(f"{path} has an open writer (non-empty WAL); close it first")
    db = sqlite3.connect(f"file:{path}?immutable=1", uri=True)
    out = {kind: {} for kind in RECORD_KINDS}
    marks = ",".join("?" for _ in RECORD_KINDS)
    for kind, data in db.execute(f"SELECT kind, data FROM records WHERE kind IN ({marks}) ORDER BY rowid",
                                 RECORD_KINDS):
        row = json.loads(data)
        out[kind][row["id"]] = row
    pending = db.execute("SELECT data FROM metadata WHERE key='pending'").fetchone()
    db.close()
    if pending and json.loads(pending[0]):
        raise ValueError(f"{path} has pending turns; finish its construction first")
    return out


def store_records(store, graph):
    """The same records from a live Store; `graph` is the retriever's view of the current revision."""
    return {**{kind: graph[kind] for kind in ("entity", "fact", "episode", "image", "alignment")},
            "turn": {t["id"]: t for t in store.all("turn")},
            "commit": {c["id"]: c for c in store.all("commit")}}


@dataclass
class MemoryGraph:
    entities: list
    facts: list                  # {"id", "s", "o", "text", "turns"}; s/o are entity nodes
    ent_facts: list              # entity node -> fact positions
    episodes: list               # {"id", "description", "source_turn_ids", "members"}
    segments: list               # {"id", "turn_ids", "members"}
    turns: dict                  # turn id -> turn record
    turn_images: dict            # turn id -> [{"id", "role", "caption"}] in attachment order
    images: dict                 # image id -> whole-image Long-CLIP vector
    crops: dict                  # crop id -> Long-CLIP vector
    visual: dict                 # entity node -> [{"crop_id", "image_id"}] (accepted alignments)
    edges: set                   # undirected fact edges, speakers included
    hub: int                     # highest fact degree; stands in for a persona without a name match
    blocked: set = field(default_factory=set)
    adj: list = field(default_factory=list)
    members: list = field(default_factory=list)   # member sets of episode nodes, then segment nodes

    @property
    def n_ent(self):
        return len(self.entities)

    @property
    def n_ep(self):
        return len(self.episodes)

    @property
    def n_nodes(self):
        return len(self.adj)

    def entity_index(self):
        return {e["id"]: i for i, e in enumerate(self.entities)}

    def kind(self, v):
        return "entity" if v < self.n_ent else "episode" if v < self.n_ent + self.n_ep else "segment"

    def ref(self, v):
        """Stable identity of a node for traces: entity / episode / commit record id, plus a readable name."""
        v = int(v)
        if v < self.n_ent:
            return {"kind": "entity", "id": self.entities[v]["id"], "name": self.entities[v]["name"]}
        if v < self.n_ent + self.n_ep:
            ep = self.episodes[v - self.n_ent]
            return {"kind": "episode", "id": ep["id"], "name": ep["description"]}
        sg = self.segments[v - self.n_ent - self.n_ep]
        return {"kind": "segment", "id": sg["id"], "name": f"turns {sg['turn_ids'][0]}..{sg['turn_ids'][-1]}"}

    def node_turns(self, v):
        """Dialogue turns a node stands for: an entity's fact evidence, an episode's or segment's turns."""
        if v < self.n_ent:
            return sorted({t for k in self.ent_facts[v] for t in self.facts[k]["turns"]})
        if v < self.n_ent + self.n_ep:
            return list(self.episodes[v - self.n_ent]["source_turn_ids"])
        return list(self.segments[v - self.n_ent - self.n_ep]["turn_ids"])


def non_bridges(entities, turns, hub):
    """Both dialogue speakers (by the speaker names recorded on the turns, not by degree) and pronoun or
    placeholder names left by extraction. Without an entity carrying the user's name, the highest-degree
    entity stands in for the persona."""
    speakers = next((t["speakers"] for t in turns.values() if t.get("speakers")), {})
    names = {v.strip().casefold() for v in speakers.values() if v}
    out, persona = set(), False
    for i, e in enumerate(entities):
        forms = {e["name"].strip().casefold()} | {a.strip().casefold() for a in e.get("aliases", [])}
        if forms & names:
            out.add(i)
            persona |= speakers.get("user", "").strip().casefold() in forms
        elif e["name"].strip().casefold() in PLACEHOLDERS:
            out.add(i)
    if not persona and hub >= 0:
        out.add(hub)
    return out


def build(records):
    entities = list(records["entity"].values())
    eidx = {e["id"]: i for i, e in enumerate(entities)}
    facts, ent_facts, edges = [], [[] for _ in entities], set()
    for f in records["fact"].values():
        s, o = eidx.get(f["subject_id"]), eidx.get(f["object_id"])
        if s is None or o is None:
            continue
        k = len(facts)
        facts.append({"id": f["id"], "s": s, "o": o, "text": f["text"],
                      "turns": sorted({ev["source_turn_id"] for ev in f.get("evidence", [])
                                       if ev.get("source_turn_id")})})
        ent_facts[s].append(k)
        if o != s:
            ent_facts[o].append(k)
            edges.add((min(s, o), max(s, o)))
    episodes = [{"id": ep["id"], "description": ep.get("description", ""),
                 "source_turn_ids": ep.get("source_turn_ids", []),
                 "members": sorted({eidx[b["entity_id"]] for b in ep.get("bindings", []) if b["entity_id"] in eidx})}
                for ep in records["episode"].values()]
    images = {iid: np.asarray(im["vector"], np.float32) for iid, im in records["image"].items()
              if im.get("vector") is not None}
    crops = {c["id"]: np.asarray(c["vector"], np.float32) for im in records["image"].values()
             for c in im.get("crops", []) if c.get("vector") is not None}
    visual = collections.defaultdict(list)
    for a in records["alignment"].values():
        i = eidx.get(a["entity_id"])
        if i is not None and a["crop_id"] in crops:
            visual[i].append({"crop_id": a["crop_id"], "image_id": a["image_id"]})
    turns = records["turn"]
    turn_images = {}
    for tid, t in turns.items():
        captions = {v["id"]: v.get("caption", "") for v in t.get("image_views") or []}
        turn_images[tid] = [{"id": im["id"], "role": im.get("role"), "caption": captions.get(im["id"], "")}
                            for im in (t.get("user_images") or []) + (t.get("assistant_images") or [])]
    # A segment's members are the entities extracted from its construction cache.
    cache_members = collections.defaultdict(set)
    for i, e in enumerate(entities):
        for cid in e.get("source_cache_ids", []):
            cache_members[cid].add(i)
    segments = []
    for c in sorted(records["commit"].values(), key=lambda c: c["revision"]):
        tids = [t for t in c["turn_ids"] if t in turns]
        if tids:
            segments.append({"id": c["id"], "turn_ids": tids, "members": sorted(cache_members[c["id"]])})
    deg = collections.Counter()
    for u, v in edges:
        deg[u] += 1
        deg[v] += 1
    hub = max(range(len(entities)), key=lambda i: deg[i]) if entities else -1
    g = MemoryGraph(entities, facts, ent_facts, episodes, segments, turns, turn_images, images, crops,
                    dict(visual), edges, hub)
    g.blocked = non_bridges(entities, turns, hub)
    g.adj = [set() for _ in entities]
    for u, v in edges:
        if u in g.blocked or v in g.blocked:
            continue                     # blocked entities stay isolated nodes, never bridges
        g.adj[u].add(v)
        g.adj[v].add(u)
    for group in episodes + segments:
        members = [m for m in group["members"] if m not in g.blocked]
        node = len(g.adj)
        g.adj.append(set(members))
        for m in members:
            g.adj[m].add(node)
        g.members.append(set(members))
    return g


def community_associations(graph, nodes):
    """The selected community's real episode/segment links from the inference adjacency.

    Blocked speakers, unselected members and cross-group clique edges are never invented.
    This adjacency is shared by training and inference.
    """
    selected = set(nodes)
    links = []
    for v in sorted(selected):
        if graph.kind(v) == "entity":
            continue
        group = graph.ref(v)
        for u in sorted(graph.adj[v] & selected):
            entity = graph.ref(u)
            links.append({"id": f"associate:{group['id']}:{entity['id']}",
                          "subject": group["id"], "object": entity["id"],
                          "relation": "associate with", "kind": "association", "directed": False,
                          "text": f"{group['name']} associate with {entity['name']}",
                          "observed": "", "valid_time": None})
    return links
