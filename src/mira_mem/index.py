"""CPU FAISS exact cosine indexes; no extra GPU context."""
import numpy as np
import faiss

faiss.omp_set_num_threads(4)


class CosineIndex:
    def __init__(self):
        self.index, self.ids, self.positions, self.vectors = None, [], {}, {}
        self.stats = {"added": 0, "rebuilds": 0, "searches": 0}

    def upsert(self, rows):
        changed, additions = False, []
        for key, vector in rows:
            vector = np.asarray(vector, dtype=np.float32).copy()
            vector /= max(float(np.linalg.norm(vector)), 1e-12)
            if key in self.vectors:
                if not np.array_equal(vector, self.vectors[key]):
                    self.vectors[key] = vector
                    changed = True
            else:
                self.positions[key] = len(self.ids)
                self.ids.append(key)
                self.vectors[key] = vector
                additions.append(key)
        if not self.ids:
            return
        if self.index is None or changed:
            self.index = faiss.IndexFlatIP(len(self.vectors[self.ids[0]]))
            self.index.add(np.ascontiguousarray([self.vectors[k] for k in self.ids], dtype=np.float32))
            self.stats["rebuilds"] += 1
        elif additions:
            self.index.add(np.ascontiguousarray([self.vectors[k] for k in additions], dtype=np.float32))
        self.stats["added"] += len(additions)

    def search(self, queries, k):
        queries = np.ascontiguousarray(queries, dtype=np.float32).copy()
        if queries.ndim == 1:
            queries = queries[None, :]
        if self.index is None:
            return [[] for _ in queries]
        faiss.normalize_L2(queries)
        scores, indices = self.index.search(queries, min(k, len(self.ids)))
        self.stats["searches"] += 1
        return [[(self.ids[int(i)], float(score)) for i, score in zip(row, values) if i >= 0]
                for row, values in zip(indices, scores)]

    def scores(self, queries):
        result = np.empty((len(queries), len(self.ids)), dtype=np.float32)
        for row, hits in enumerate(self.search(queries, len(self.ids))):
            for key, value in hits:
                result[row, self.positions[key]] = value
        return result

