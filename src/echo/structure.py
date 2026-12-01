"""Structural-track inputs, from ECHO's StructuralTrackExtractor.py.

Atomic snapshot of a node: [degree, h-index iterations 1..T-2, coreness], each column min-max normalised
over the graph. A node's sequence holds its own snapshot followed by the mean snapshot of each exact BFS
ring at distance 1..L (zeros once the BFS is exhausted). The query-dependent QAPE term (d(v, Q) / L on
every entry) is added at scoring time.
"""
import numpy as np


def coreness(adj):
    n = len(adj)
    deg = np.array([len(a) for a in adj], dtype=np.int64)
    max_degree = int(deg.max()) if n else 0
    buckets = [set() for _ in range(max_degree + 1)]
    for v, d in enumerate(deg):
        buckets[d].add(v)
    core = deg.copy()
    removed = set()
    for d in range(max_degree + 1):
        while buckets[d]:
            v = buckets[d].pop()
            if v in removed:
                continue
            removed.add(v)
            core[v] = d
            for u in adj[v]:
                if u not in removed and deg[u] > d:
                    buckets[deg[u]].discard(u)
                    deg[u] -= 1
                    buckets[deg[u]].add(u)
    return core


def atomic_snapshots(adj, T=10):
    """[degree, h-index iterations 1..T-2, coreness], min-max normalised per column -> (N, T)."""
    n = len(adj)
    snaps = np.zeros((n, T), dtype=np.float32)
    snaps[:, 0] = [len(a) for a in adj]
    for t in range(1, T - 1):
        for v in range(n):
            deg = len(adj[v])
            if deg == 0:
                continue
            buckets = np.zeros(deg + 1, dtype=np.int64)
            for u in adj[v]:
                buckets[min(int(snaps[u, t - 1]), deg)] += 1
            count, h = 0, 0
            for k in range(deg, -1, -1):
                count += buckets[k]
                if count >= k:
                    h = k
                    break
            snaps[v, t] = h
    snaps[:, -1] = coreness(adj)
    lo, hi = snaps.min(axis=0), snaps.max(axis=0)
    return (snaps - lo) / (hi - lo + 1e-9)


def ring_sequence(adj, atomic, v, L):
    """seq[0] = a_v; seq[k] = mean of a_u over the exact BFS ring at distance k (0 once exhausted)."""
    seq = np.zeros((L + 1, atomic.shape[1]), dtype=np.float32)
    seq[0] = atomic[v]
    visited, level = {v}, [v]
    for k in range(1, L + 1):
        nxt = []
        for u in level:
            for w in adj[u]:
                if w not in visited:
                    visited.add(w)
                    nxt.append(w)
        if not nxt:
            break
        seq[k] = atomic[nxt].mean(axis=0)
        level = nxt
    return seq


def multi_source_dist(adj, sources, max_depth):
    dist = {s: 0 for s in sources}
    frontier = list(dist)
    d = 0
    while frontier and d < max_depth:
        d += 1
        nxt = []
        for u in frontier:
            for v in adj[u]:
                if v not in dist:
                    dist[v] = d
                    nxt.append(v)
        frontier = nxt
    return dist
