"""Trained ECHO on a live MIRA memory: query-guided background communities.

Seeds are the data entities HSGM matched to the planner's query vertices (vertex_map), never all
participants of matched episodes. The deployed configuration searches one community from the best
hypothesis (hyp_k=1); with hyp_k > 1 the next hypotheses are searched separately and unioned. For a question with an image, the segment where the most
similar memory photo was shared is an extra seed. A community reaches the Reader only as original
dialogue turns: those of its episode and segment nodes that the factual branch has not already
retrieved, strongest first, up to the turn limit.
"""
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from .engine import Engine, NodeCache, ball, hypothesis_views
from .features import query_text
from .graph import build, store_records, community_associations
from .model import DMoE
from .search import Searcher

FORMAT = "mira-echo-v1"


def load_checkpoint(directory, device="cpu"):
    directory = Path(directory)
    config = json.loads((directory / "config.json").read_text())
    if config.get("format") != FORMAT:
        raise ValueError(f"{directory} is not a {FORMAT} checkpoint")
    model = DMoE(**config["model"])
    model.load_state_dict(torch.load(directory / "model.pt", map_location="cpu", weights_only=True))
    digest = hashlib.sha256((directory / "model.pt").read_bytes() + (directory / "config.json").read_bytes())
    return model.to(device).eval(), config, "echo-" + digest.hexdigest()[:16]


class MemoryIndex:
    """ECHO's graph and lazily computed node inputs for one memory revision."""

    def __init__(self, g, clip, config):
        self.g, self.nodes = g, NodeCache(g, clip, config)
        self.entity = g.entity_index()
        self.image_ids = sorted(g.images)
        self.image_vecs = (np.stack([g.images[i] for i in self.image_ids]) if self.image_ids
                           else np.zeros((0, clip.dim), np.float32))
        segment_of = {t: g.n_ent + g.n_ep + j for j, sg in enumerate(g.segments) for t in sg["turn_ids"]}
        turn_of = {im["id"]: t for t, ims in g.turn_images.items() for im in ims}
        self.image_segment = {i: segment_of.get(turn_of.get(i)) for i in self.image_ids}

    def photo_segment(self, vector):
        """Segment node where the memory photo most similar to `vector` was shared."""
        if not self.image_ids:
            return None
        q = np.asarray(vector, np.float32)
        q = q / max(float(np.linalg.norm(q)), 1e-12)
        return self.image_segment.get(self.image_ids[int(np.argmax(self.image_vecs @ q))])


class EchoBackground:
    def __init__(self, directory, clip, device=None, image_encoder=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        # Optional Long-CLIP encoder for memories whose stored image vectors live in another space
        # (e.g. Qwen3-VL). ECHO's trained graph and query-image seeds stay in Long-CLIP space.
        self.image_encoder = image_encoder
        self.model, self.config, self.version = load_checkpoint(directory, self.device)
        if clip.version != self.config["clip"]:
            raise ValueError(f"ECHO was trained on {self.config['clip']} features, not {clip.version}")
        self.clip = clip
        # Background turns shown to the Reader; None keeps the checkpoint's configured value.
        self.max_turns = None
        self._store, self._revision, self._index = None, None, None

    def bind(self, clip):
        """The same loaded model over another Long-CLIP handle, with its own per-memory index cache."""
        other = copy.copy(self)
        other.clip, other._store, other._revision, other._index = clip, None, None, None
        return other

    def index(self, store, graph):
        if self._index is None or self._store is not store or self._revision != store.revision:
            records = store_records(store, graph)
            if self.image_encoder is not None:
                for image in records["image"].values():
                    if image.get("path") and image.get("vector") is not None:
                        image["vector"] = self.image_encoder([image["path"]])[0]
                    for crop in image.get("crops", []):
                        if crop.get("path") and crop.get("vector") is not None:
                            crop["vector"] = self.image_encoder([crop["path"]])[0]
            self._index = MemoryIndex(build(records), self.clip, self.config)
            self._store, self._revision = store, store.revision
        return self._index

    def seeds(self, idx, match, query_images):
        """(best seeds, hypotheses, visual seeds) as node lists, blocked nodes removed."""
        g, cfg = idx.g, self.config
        ranked = sorted(match.get("matches", []), key=lambda m: -m["weight"])
        hyps = [h for h in (sorted({idx.entity[e] for e in m["vertex_map"].values() if e in idx.entity})
                            for m in ranked) if h]
        seeds = [v for v in hyps[0] if v not in g.blocked] if hyps else []
        hyps = [h for h in ([v for v in h if v not in g.blocked] for h in hyps) if h]
        visual = []
        if cfg["visual_seeds"] == "segment":
            for image in query_images:
                node = idx.photo_segment(image["vector"])
                if node is not None and node not in visual:
                    visual.append(node)
        if visual:
            seeds = list(dict.fromkeys(seeds + visual))
            hyps = [list(dict.fromkeys(h + visual)) for h in (hyps or [seeds])]
        return seeds, hyps, visual

    def search(self, store, graph, match, current, *, background_query=None, exclude_turns=()):
        """Search a background community and choose the turns that represent it.

        exclude_turns are turns the Reader already receives (the factual branch's context); they are
        left out before the turn limit applies, so the limit is spent on new turns only."""
        start = time.perf_counter()
        cfg = self.config
        result = {"model": self.version, "revision": store.revision,
                  "query_source": "background_query" if background_query is not None else "original_query"}
        idx = self.index(store, graph)
        g = idx.g
        query_images = []
        for a in current.get("user_images", []):
            if self.image_encoder is not None and a.get("path"):
                query_images.append({"id": a["id"], "caption": (a.get("caption") or ""),
                                     "vector": self.image_encoder([a["path"]])[0]})
                continue
            d = store.get("image_cache", a["id"]) or store.get("query_image", a["id"])
            if d and d.get("vector") is not None:
                query_images.append(d)
        seeds, hyps, visual = self.seeds(idx, match, query_images)
        if not seeds:
            return {**result, "status": "no_seeds", "seconds": round(time.perf_counter() - start, 3)}
        question = current["user"] if background_query is None else background_query
        text = query_text(question, [d.get("caption", "") for d in query_images])
        qvec = self.clip.text([text])[0]
        found, best, views = set(), {}, hypothesis_views(seeds, hyps, cfg["hyp_k"])
        for view in views:
            _, nodes, hops = ball(g.adj, view, cfg["radius"], cfg["L"])
            table, seq = idx.nodes.table(nodes)
            scores = Engine(table, seq, cfg, self.device).score(self.model, np.arange(len(nodes)), hops, qvec)
            full = np.full(g.n_nodes, -np.inf)
            full[nodes] = scores
            found |= Searcher(g.adj, full, cfg["tau"]).search(view, max_hops=cfg["radius"])
            for v, s in zip(nodes.tolist(), scores.tolist()):
                best[v] = max(best.get(v, 0.0), s)
        # A turn's weight is the summed score of the community's episode and segment nodes that
        # contain it. Entity nodes shape the community but do not vote: an entity stands for every
        # turn of every fact it appears in, which spreads weight over turns outside the topic.
        exclude, weight, repeats = set(exclude_turns), {}, set()
        for v in found:
            if v < g.n_ent:
                continue
            for t in g.node_turns(v):
                if t in g.turns and g.turns[t]["ordinal"] < current["ordinal"]:
                    if t in exclude:
                        repeats.add(t)
                    else:
                        weight[t] = weight.get(t, 0.0) + best[v]
        limit = self.max_turns or cfg["max_turns"]
        chosen = sorted(weight, key=lambda t: (-weight[t], g.turns[t]["ordinal"]))[:limit]
        return {**result, "status": "ok", "query_text": text, "tau": cfg["tau"], "max_turns": limit,
                "turn_sources": "episode+segment", "candidate_turns": len(weight),
                "already_retrieved_turns": len(repeats),
                "seeds": [g.ref(v) for v in seeds], "visual_seeds": [g.ref(v) for v in visual],
                "hypotheses": [[g.ref(v) for v in view] for view in views],
                "community": [{**g.ref(v), "score": round(best[v], 4)}
                              for v in sorted(found, key=lambda v: (-best[v], v))],
                "association_edges": community_associations(g, found),
                "turns": [{"turn_id": t, "weight": round(weight[t], 4)}
                          for t in sorted(chosen, key=lambda t: g.turns[t]["ordinal"])],
                "seconds": round(time.perf_counter() - start, 3)}
