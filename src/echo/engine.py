"""DMoE scoring and per-hypothesis community search, shared by inference and training."""
import numpy as np
import torch

from .features import FEAT_KEYS, node_features
from .search import Searcher
from .structure import atomic_snapshots, multi_source_dist, ring_sequence

# Original ECHO feeds raw Long-CLIP outputs: text and coarse image rows have norm ~10-13, FME image regions
# ~1. MIRA's vectors are L2-normalised, so `feature_scale` restores that magnitude where ECHO had it.
SCALED = ("cg_text_embedding", "fg_text_embeddings", "cg_image_embedding")


class NodeCache:
    """ECHO inputs of one graph, computed when a node is first needed (Long-CLIP caches the texts)."""

    def __init__(self, g, clip, config):
        self.g, self.clip, self.config = g, clip, config
        self.atomic = atomic_snapshots(g.adj, config["T"])
        self.rows = {}

    def table(self, nodes):
        nodes = [int(v) for v in nodes]
        missing = [v for v in dict.fromkeys(nodes) if v not in self.rows]
        if missing:
            f = node_features(self.g, missing, self.clip, self.config["k_text"], self.config["k_img"])
            for i, v in enumerate(missing):
                self.rows[v] = ({k: f[k][i] for k in FEAT_KEYS},
                                ring_sequence(self.g.adj, self.atomic, v, self.config["L"]))
        table = {k: np.stack([self.rows[v][0][k] for v in nodes]) for k in FEAT_KEYS}
        return table, np.stack([self.rows[v][1] for v in nodes])


class Engine:
    """Model inputs for rows of a node table: features, ring sequences padded to struct_dim, QAPE."""

    def __init__(self, table, seq, config, device):
        self.device, self.L, self.S = device, config["L"], config["model"]["struct_dim"]
        self.scale = config["feature_scale"]
        self.t = {k: torch.from_numpy(np.ascontiguousarray(table[k], np.float32)).to(device) for k in FEAT_KEYS}
        for k in SCALED:
            self.t[k] = self.t[k] * self.scale
        self.seq = torch.from_numpy(np.ascontiguousarray(seq, np.float32)).to(device)

    def inputs(self, rows, hops, qvec):
        idx = torch.as_tensor(rows, device=self.device)
        f = {k: self.t[k][idx] for k in FEAT_KEYS}
        seq = self.seq[idx]
        st = torch.zeros(len(idx), self.L + 1, self.S, device=self.device)
        st[:, :, :seq.shape[-1]] = seq
        st = st + (torch.as_tensor(hops, device=self.device, dtype=torch.float32) / self.L).view(-1, 1, 1)
        q = torch.as_tensor(np.asarray(qvec), device=self.device, dtype=torch.float32) * self.scale
        if q.dim() == 1:
            q = q.unsqueeze(0).expand(len(idx), -1)
        return f, st, q

    @torch.no_grad()
    def score(self, model, rows, hops, qvec):
        model.eval()
        out = []
        for s in range(0, len(rows), 4096):
            f, st, q = self.inputs(rows[s:s + 4096], hops[s:s + 4096], qvec)
            out.append(model(f, st, q)[1].squeeze(-1).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0, np.float32)


def ball(adj, seeds, radius, L):
    """Nodes within `radius` of the seeds and their QAPE distances (capped at L + 1)."""
    dist = multi_source_dist(adj, seeds, max(radius, L))
    nodes = np.array(sorted(v for v, d in dist.items() if d <= radius), dtype=np.int64)
    hops = np.array([min(dist.get(int(v), L + 1), L + 1) for v in nodes], dtype=np.float32)
    return dist, nodes, hops


def hypothesis_views(seeds, hyps, hyp_k):
    """Seed sets searched separately: the best hypothesis, then the next hyp_k - 1 distinct ones."""
    out = [list(seeds)]
    for h in hyps[1:hyp_k]:
        if set(h) != set(seeds):
            out.append(list(h))
    return out


def community(adj, views, tau, radius):
    """Union of the communities ECHO's searcher grows from each (seeds, full score array) view."""
    found = set()
    for seeds, full in views:
        found |= Searcher(adj, full, tau).search(seeds, max_hops=radius)
    return found
