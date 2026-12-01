"""ECHO's Progressive community search (ESG objective), from sources/ECHO-anonymous/Searcher.py.

ESG(C) = (sum of node scores in C - mean graph score * |C|) / |C|^tau. Starting from the seeds, the
best-scored frontier node joins while it raises ESG; the result is the part of the joined set that is
connected to the seeds.
"""
import heapq

import numpy as np


class Searcher:
    def __init__(self, adj, node_scores: np.ndarray, tau=0.03):
        self.adj = adj
        self.node_scores = node_scores
        self.tau = tau
        valid = node_scores[np.isfinite(node_scores)]
        self.avg_graph_score = float(np.mean(valid)) if len(valid) else 0.0

    def k_hop(self, start, k):
        visited, cur = set(), set(start)
        for _ in range(k):
            nxt = set()
            for x in cur:
                visited.add(x)
                nxt.update(n for n in self.adj[x] if n not in visited)
            cur = nxt
        return cur - visited

    def search(self, query_nodes, max_hops=10):
        return self.generate_induced_graph(query_nodes, self.search_progressive(query_nodes, max_hops))

    def generate_induced_graph(self, query_nodes, candidates):
        community, cand = set(query_nodes), set(candidates)
        queue = list(query_nodes)
        while queue:
            node = queue.pop()
            new = (self.adj[node] & cand) - community
            queue.extend(new)
            community.update(new)
        return community

    def _esg(self, nodes):
        if not nodes:
            return -float("inf")
        n_c = len(nodes)
        return (float(np.sum(self.node_scores[nodes])) - self.avg_graph_score * n_c) / (n_c ** self.tau)

    def search_progressive(self, query_nodes, max_hops=10):
        allowed = set()
        for k in range(max_hops + 1):
            allowed.update(self.k_hop(set(query_nodes), k))
        community = set(query_nodes)
        visited = set(community)
        heap = []

        def push(node):
            for nb in self.adj[node]:
                if nb not in visited and nb in allowed:
                    visited.add(nb)
                    heapq.heappush(heap, (-self.node_scores[nb], nb))

        for q in query_nodes:
            push(q)
        best = self._esg(list(community))
        while heap:
            _, u = heapq.heappop(heap)
            new = self._esg(list(community) + [u])
            if new > best:
                best = new
                community.add(u)
                push(u)
            else:
                break
        return community
