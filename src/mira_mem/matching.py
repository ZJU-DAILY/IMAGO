"""ViTA-HG's native HSGM, copied into this package; no Python search fallback."""
import time
import numpy as np
from . import _hsgm

MATCHER_VERSION = "vita-hg-native-exact-v1"


class NativeMatcher:
    """Own the immutable native graph for one published memory revision."""
    def __init__(self, entities, episodes):
        self.entity_ids, self.episode_ids = list(entities), list(episodes)
        self.index = None
        if not entities or not episodes:
            return
        positions = {eid: i for i, eid in enumerate(self.entity_ids)}
        nodes = np.ascontiguousarray([entities[e]["vector"] for e in self.entity_ids], dtype=np.float32)
        edges = []
        for eid in self.episode_ids:
            episode = episodes[eid]
            members = sorted({positions[b["entity_id"]] for b in episode["bindings"]})
            vector = np.ascontiguousarray(episode["vector"], dtype=np.float32)
            if vector.shape != (nodes.shape[1],):
                raise ValueError("Episode embedding dimension differs from entity embeddings")
            edges.append((members, vector))
        self.index = _hsgm.HsgmIndex(len(nodes), nodes.shape[1], nodes.shape[1], nodes.ravel(), edges)

    def match(self, plan, emb, settings):
        start = time.perf_counter()
        result = {"feasible": False, "terminals": {}, "matches": [], "matched_episodes": [],
                  "source": "hsgm_cpp", "implementation": MATCHER_VERSION, "exact": False,
                  "search_nodes": 0}
        vertices, edges = plan["vertices"], plan["hyperedges"]
        if self.index is None or not vertices or not edges:
            return result
        qpos = {v["id"]: i for i, v in enumerate(vertices)}
        covered = {q for edge in edges for q in edge["vertices"]}
        if set(qpos) != covered:
            return {**result, "error": "Query vertices must all occur in a query hyperedge"}
        nodes = np.ascontiguousarray(emb.text([v["text"] for v in vertices]), dtype=np.float32)
        vectors = emb.text([e["text"] for e in edges])
        qedges = [(sorted({qpos[q] for q in e["vertices"]}), np.ascontiguousarray(v, dtype=np.float32))
                  for e, v in zip(edges, vectors)]
        native = self.index.match(len(nodes), nodes.ravel(), qedges, k=settings.match_k,
                                  eps=0.0, tau_node=settings.match_tau, tau_edge=settings.match_tau)
        top = native["topk"]
        if native["feasible"] and top:
            scores = np.asarray([m["raw"] for m in top], dtype=np.float64)
            weights = np.exp((scores - scores.max()) / 0.3)
            weights /= weights.sum()
            terminals, matched = {}, set()
            for match, weight in zip(top, weights):
                vm = {v["id"]: self.entity_ids[d] for v, d in zip(vertices, match["vmap"])}
                em = {e["id"]: self.episode_ids[d] for e, d in zip(edges, match["emap"])}
                for eid in vm.values():
                    terminals[eid] = terminals.get(eid, 0.0) + float(weight)
                matched.update(em.values())
                result["matches"].append({"score": match["raw"], "weight": float(weight),
                                          "vertex_map": vm, "episode_map": em})
            total = sum(terminals.values())
            result.update(feasible=True, terminals={e: w / total for e, w in terminals.items()},
                          matched_episodes=sorted(matched))
        result.update(exact=bool(native["exact"]), search_nodes=native["node_count"],
                      preprocess_ms=native["preprocess_ms"], search_ms=native["search_ms"],
                      total_edge_candidates=native["total_edge_cands"],
                      seconds=round(time.perf_counter() - start, 6))
        return result


def match_hypergraph(plan, entities, episodes, emb, settings, indexes=None):
    """Convenience API; Retriever retains a NativeMatcher across queries."""
    return NativeMatcher(entities, episodes).match(plan, emb, settings)
