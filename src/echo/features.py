"""Long-CLIP node features in ECHO's layout (FME fine-grained + coarse-grained, text and image).

Text: an entity is a document of sentences = its name (and aliases) followed by its fact texts in
chronological order; an episode is its description; a segment is its turns ("User: ... Assistant: ...",
plus the captions of attached images). cg_text = Long-CLIP of the whole document; fg_text = ECHO's
coherence DP over the sentence embeddings -> at most K segment means (zero-padded).
Images: an entity's aligned crops (fg: up to K vectors, k-means when more; cg: mean of their whole
images), or else the whole images attached to the entity's source turns as its coarse image; a segment's
images are the pictures attached to its turns. Episodes have no image.
"""
import re
import sqlite3

import numpy as np

FEAT_KEYS = ["cg_text_embedding", "fg_text_embeddings", "fg_text_exists", "cg_text_exists",
             "cg_image_embedding", "fg_image_embeddings", "fg_image_exists", "cg_image_exists"]


class VectorCache:
    """Long-CLIP's cache interface (vector / save_vector) on a standalone SQLite file, for training."""

    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS vectors(key TEXT PRIMARY KEY, data BLOB NOT NULL)")
        self.unsaved = 0

    def vector(self, key):
        row = self.db.execute("SELECT data FROM vectors WHERE key=?", (key,)).fetchone()
        return np.frombuffer(row[0], dtype=np.float32).copy() if row else None

    def save_vector(self, key, vec):
        self.db.execute("INSERT OR IGNORE INTO vectors VALUES (?,?)", (key, np.asarray(vec, np.float32).tobytes()))
        self.unsaved += 1
        if self.unsaved >= 1000:
            self.commit()

    def commit(self):
        self.db.commit()
        self.unsaved = 0


def split_sentences(text):
    parts = [p.strip() for p in re.split(r"(?<=[.!?;。！？；])\s+|\n+", text or "") if p.strip()]
    return parts or ([text.strip()] if text and text.strip() else [])


def dp_segments(emb, k_max, window=50):
    """ECHO FME._text_step3_dp_segmentation on L2-normalised rows; returns segment boundaries.

    The maximum segment length grows with n, so long documents (n > 50*K) still get K segments instead
    of collapsing to one.
    """
    n = len(emb)
    if n <= 1:
        return [0, n]
    k_eff = min(n, k_max)
    w = max(window, int(np.ceil(2 * n / k_eff)))
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    u = np.divide(emb, norms, out=np.zeros_like(emb), where=norms != 0)
    pref = np.vstack([np.zeros((1, u.shape[1]), u.dtype), np.cumsum(u, axis=0)])
    lam = float(np.mean(np.linalg.norm(u[:-1] + u[1:], axis=1) / 2))
    dp = np.full((k_eff + 1, n + 1), -np.inf)
    parent = np.zeros((k_eff + 1, n + 1), dtype=np.int64)
    dp[0, 0] = 0.0
    for k in range(1, k_eff + 1):
        for i in range(k, n + 1):
            js = np.arange(max(k - 1, i - w), i)
            prev = dp[k - 1, js]
            ok = np.isfinite(prev)
            if not ok.any():
                continue
            js, prev = js[ok], prev[ok]
            coh = np.linalg.norm(pref[i] - pref[js], axis=1) / (i - js)
            score = prev + coh - lam
            b = int(np.argmax(score))
            dp[k, i], parent[k, i] = score[b], js[b]
    best_k = int(np.argmax(dp[1:, n])) + 1
    bounds, i = [n], n
    for k in range(best_k, 0, -1):
        i = int(parent[k, i])
        bounds.append(i)
    return sorted(set(bounds))


def fg_from_sentences(sent_emb, k, dim):
    out = np.zeros((k, dim), np.float32)
    if len(sent_emb) == 0:
        return out, 0
    b = dp_segments(sent_emb, k)
    segs = [sent_emb[b[i]:b[i + 1]].mean(axis=0) for i in range(len(b) - 1)][:k]
    out[:len(segs)] = segs
    return out, len(segs)


def kmeans(x, k, iters=50, seed=0):
    rng = np.random.default_rng(seed)
    c = x[rng.choice(len(x), k, replace=False)].copy()
    for _ in range(iters):
        lab = np.argmin(((x[:, None] - c[None]) ** 2).sum(-1), axis=1)
        new = np.stack([x[lab == j].mean(0) if (lab == j).any() else c[j] for j in range(k)])
        if np.allclose(new, c):
            break
        c = new
    sizes = np.bincount(lab, minlength=k)
    return c[np.argsort(-sizes)]


def entity_doc(g, e, ordinal):
    ent = g.entities[e]
    head = ent["name"] + (f" (also called {', '.join(ent['aliases'])})" if ent.get("aliases") else "")
    facts = sorted(g.ent_facts[e], key=lambda f: (min([ordinal.get(t, 10 ** 6) for t in g.facts[f]["turns"]]
                                                       or [10 ** 6]), f))
    return [head] + [g.facts[f]["text"] for f in facts]


def turn_unit(g, tid):
    t = g.turns[tid]
    text = f"User: {t.get('user', '').strip()} Assistant: {t.get('assistant', '').strip()}"
    captions = [im["caption"] for im in g.turn_images.get(tid, []) if im["caption"]]
    return text + (" Images: " + " ".join(captions) if captions else "")


def node_text(g, v, ordinal):
    """(sentences, whole document) of a node."""
    if v < g.n_ent:
        sents = entity_doc(g, v, ordinal)
        return sents, ". ".join(sents)
    if v < g.n_ent + g.n_ep:
        desc = g.episodes[v - g.n_ent]["description"]
        return split_sentences(desc) or [desc or "event"], desc or "event"
    units = [turn_unit(g, t) for t in g.segments[v - g.n_ent - g.n_ep]["turn_ids"]]
    return units, " ".join(units)


def unit(m):
    return m / max(np.linalg.norm(m), 1e-12)


def node_images(g, v, k, dim):
    """(cg image, cg mask, fg images (k, dim), number of fg images) of a node."""
    cg, cg_m, fg, fg_n = np.zeros(dim, np.float32), 0.0, np.zeros((k, dim), np.float32), 0
    if v < g.n_ent:
        refs = g.visual.get(v, [])
        crops = list(dict.fromkeys(r["crop_id"] for r in refs if r["crop_id"] in g.crops))
        if crops:
            x = np.stack([g.crops[c] for c in crops])
            cent = kmeans(x, k) if len(x) > k else x
            fg[:len(cent)], fg_n = cent, len(cent)
            whole = [g.images[r["image_id"]] for r in refs if r["image_id"] in g.images]
            if whole:
                cg, cg_m = unit(np.mean(whole, axis=0)), 1.0
        if not cg_m:                     # weaker reference: whole images of the entity's source turns
            ims = [im["id"] for t in g.entities[v].get("source_turn_ids", [])
                   for im in g.turn_images.get(t, []) if im["id"] in g.images]
            if ims:
                cg, cg_m = unit(np.mean([g.images[i] for i in dict.fromkeys(ims)], axis=0)), 1.0
    elif v >= g.n_ent + g.n_ep:
        sg = g.segments[v - g.n_ent - g.n_ep]
        ims = list(dict.fromkeys(im["id"] for t in sg["turn_ids"] for im in g.turn_images.get(t, [])
                                 if im["id"] in g.images))
        if ims:
            x = np.stack([g.images[i] for i in ims])
            cg, cg_m = unit(x.mean(0)), 1.0
            cent = kmeans(x, k) if len(x) > k else x
            fg[:len(cent)], fg_n = cent, len(cent)
    return cg, cg_m, fg, fg_n


def encode(clip, texts, chunk=4096):
    uniq = list(dict.fromkeys(texts))
    vecs = {}
    for s in range(0, len(uniq), chunk):
        part = uniq[s:s + chunk]
        vecs.update(zip(part, clip.text(part)))
        if hasattr(clip.store, "commit"):
            clip.store.commit()
    return vecs


def node_features(g, nodes, clip, k_text=5, k_img=5):
    """ECHO's semantic inputs for `nodes`, as arrays aligned with that list."""
    dim, n = clip.dim, len(nodes)
    ordinal = {t: row["ordinal"] for t, row in g.turns.items()}
    texts = [node_text(g, v, ordinal) for v in nodes]
    vec = encode(clip, [s for sents, _ in texts for s in sents] + [doc for _, doc in texts])
    out = {"cg_text_embedding": np.zeros((n, dim), np.float32),
           "fg_text_embeddings": np.zeros((n, k_text, dim), np.float32),
           "cg_image_embedding": np.zeros((n, dim), np.float32),
           "fg_image_embeddings": np.zeros((n, k_img, dim), np.float32)}
    fg_n, cg_m, fg_img_n = np.zeros(n), np.zeros(n), np.zeros(n)
    for i, (v, (sents, doc)) in enumerate(zip(nodes, texts)):
        out["cg_text_embedding"][i] = vec[doc]
        out["fg_text_embeddings"][i], fg_n[i] = fg_from_sentences(np.stack([vec[s] for s in sents]), k_text, dim)
        out["cg_image_embedding"][i], cg_m[i], out["fg_image_embeddings"][i], fg_img_n[i] = node_images(g, v, k_img, dim)
    out["fg_text_exists"] = (fg_n > 0).astype(np.float32)[:, None]
    out["cg_text_exists"] = np.ones((n, 1), np.float32)
    out["cg_image_exists"] = cg_m.astype(np.float32)[:, None]
    out["fg_image_exists"] = (fg_img_n > 0).astype(np.float32)[:, None]
    return out


def query_text(question, captions=()):
    """The question, plus captions of the images attached to it."""
    captions = [c for c in captions if c]
    return question + (f" (attached image: {' '.join(captions)})" if captions else "")
