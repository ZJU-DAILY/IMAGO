"""Batched, persistent text embeddings, separate from the CLIP vector space."""
import json
import time
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
import httpx
import numpy as np
from .util import stable_id


class TextEmbedding:
    def __init__(self, config_path, store, model="qwen3.7-text-embedding", dim=1024, batch_size=20):
        cfg = json.loads(Path(config_path).read_text(encoding="utf-8-sig"))
        parts = urlsplit(cfg["base-url"].strip().rstrip("/"))
        path = parts.path.rstrip("/") or "/v1"
        for suffix in ("/chat/completions", "/embeddings", "/models"):
            if path.endswith(suffix):
                path = path[:-len(suffix)]
        self.url = urlunsplit((parts.scheme, parts.netloc, path + "/embeddings", parts.query, ""))
        self._key = cfg["api-key"].strip()
        self.model, self.dim, self.store, self.batch_size = model, dim, store, batch_size
        self.version = stable_id("text_api_v1", self.url, model, dim, "plain-text-l2")
        self.hot = {}
        self.client = httpx.Client(timeout=httpx.Timeout(120, connect=15), follow_redirects=False)
        self.stats = {"requests": 0, "texts_encoded": 0, "cache_hits": 0, "prompt_tokens": 0}

    def text(self, texts):
        if not texts:
            return np.empty((0, self.dim), np.float32)
        if any(not isinstance(t, str) or not t.strip() for t in texts):
            raise ValueError("Embedding inputs must be nonempty text")
        keys = [stable_id("emb", self.version, t) for t in texts]
        pending, result = {}, [None] * len(texts)
        for i, (key, value) in enumerate(zip(keys, texts)):
            cached = self.hot.get(key)
            if cached is None:
                cached = self.store.vector(key)
            if cached is not None:
                if cached.shape != (self.dim,) or not np.isfinite(cached).all():
                    raise ValueError("Invalid cached text vector")
                result[i] = cached
                self.hot[key] = cached
                self.stats["cache_hits"] += 1
            else:
                pending.setdefault(key, value)
        missing = list(pending)
        for start in range(0, len(missing), self.batch_size):
            batch = missing[start:start + self.batch_size]
            values = [pending[k] for k in batch]
            vectors = self._request(values)
            for key, vector in zip(batch, vectors):
                self.hot[key] = vector
                self.store.save_vector(key, vector)
        return np.stack([v if v is not None else self.hot[k] for k, v in zip(keys, result)])

    def _request(self, texts):
        for attempt in range(3):
            start = time.perf_counter()
            try:
                r = self.client.post(self.url, headers={"Authorization": "Bearer " + self._key},
                    json={"model": self.model, "input": texts, "encoding_format": "float"})
            except httpx.RequestError as exc:
                if attempt == 2:
                    raise RuntimeError("Text embedding transport failure: " + type(exc).__name__) from None
                time.sleep(2 ** attempt)
                continue
            if r.status_code in (429, 502, 503, 504) and attempt < 2:
                time.sleep(2 ** attempt)
                continue
            if r.status_code != 200:
                try:
                    error = r.json().get("error", {})
                    detail = error.get("message", "") if isinstance(error, dict) else str(error)
                except (ValueError, AttributeError):
                    detail = "Non-JSON error"
                detail = str(detail).replace(self._key, "[REDACTED]")[:300]
                raise RuntimeError(f"Text embedding HTTP {r.status_code}: {detail}")
            payload = r.json()
            rows = sorted(payload["data"], key=lambda x: x["index"])
            if [x["index"] for x in rows] != list(range(len(texts))):
                raise ValueError("Embedding response indices do not match inputs")
            vectors = np.asarray([x["embedding"] for x in rows], dtype=np.float32)
            if vectors.shape != (len(texts), self.dim) or not np.isfinite(vectors).all():
                raise ValueError("Embedding response dimension or values invalid")
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            if np.any(norms <= 0):
                raise ValueError("Embedding response contains a zero vector")
            vectors /= norms
            usage = payload.get("usage", {})
            self.stats["requests"] += 1
            self.stats["texts_encoded"] += len(texts)
            self.stats["prompt_tokens"] += usage.get("prompt_tokens", 0)
            self.store.log_call({"kind": "text_embedding", "model": self.model, "status": 200,
                "count": len(texts), "usage": usage, "seconds": round(time.perf_counter() - start, 4)})
            return vectors
        raise RuntimeError("Text embedding retries exhausted")


class SplitEmbedding:
    """Existing graph clients use text(); visual retrieval explicitly uses visual_text()."""
    def __init__(self, text, clip):
        self.text_backend, self.clip = text, clip
        self.dim, self.version = text.dim, text.version

    def text(self, values):
        return self.text_backend.text(values)

    def visual_text(self, values):
        return self.clip.text(values)

    def image(self, paths):
        return self.clip.image(paths)

    @property
    def stats(self):
        return {"text_api": self.text_backend.stats, "clip": self.clip.stats}
