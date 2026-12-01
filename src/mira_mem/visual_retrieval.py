"""Pixel and sending-message retrieval over original images, fused by standardised similarity."""
import numpy as np

CHANNELS = ("pixel_text", "pixel_image", "sending_context")


def image_scores(index, metadata, queries, allowed):
    """Every eligible image's best cosine similarity over the queries and over the vectors indexed
    for it: the whole image and its crops, or the message that sent it."""
    best = {}
    if len(queries) == 0 or not index.ids:
        return best
    for hits in index.search(np.asarray(queries), len(index.ids)):
        for key, score in hits:
            row = metadata[key]
            iid = row["image_id"]
            if iid in allowed and score > best.get(iid, {}).get("score", -2):
                best[iid] = {**row, "score": score}
    return best


def standardized(scores):
    """One channel's similarities as z-scores over the eligible images: how far an image stands out
    from the user's other images for this question. A channel with a single image or with no
    spread cannot tell images apart and contributes nothing; with two images it is a plain vote."""
    if len(scores) < 2:
        return {}
    values = np.asarray(list(scores.values()), dtype=np.float64)
    mean, spread = values.mean(), values.std()
    if spread < 1e-6:
        return {}
    return {iid: float((value - mean) / spread) for iid, value in scores.items()}


def fuse(channels):
    """Rank images by the sum of their standardised similarities. Cosine values of text against
    pixels, image against pixels and text against text lie on different scales, so raw values of
    different channels are never compared or added; an image a channel has no evidence for is
    average (zero) in it."""
    z = {name: standardized({iid: row["score"] for iid, row in rows.items()})
         for name, rows in channels.items()}
    described = {}
    for name in CHANNELS:
        for iid, row in channels.get(name, {}).items():
            described.setdefault(iid, row)
    fused = []
    for iid, row in described.items():
        parts = {name: z[name][iid] for name in channels if iid in z[name]}
        fused.append({**row, "score": float(sum(parts.values())), "standardized": parts,
                      "similarity": {name: rows[iid]["score"] for name, rows in channels.items() if iid in rows}})
    return sorted(fused, key=lambda r: (-r["score"], r["image_id"]))


def retrieve_visual(retriever, plan, current, graph):
    """Fused image recall: the top visual_k images by summed standardised similarity. Up to three
    channels give evidence for an image: the question's text against its pixels, the question's
    attached images against its pixels, and the question's text against the message that sent it."""
    # The planner refines retrieval; it cannot switch off image recall.
    base_queries = list(dict.fromkeys(q for q in (current.get("user"), plan.get("query"))
                                      if isinstance(q, str) and q.strip()))
    items = list(plan["visual_items"])
    attached = [a["id"] for a in current.get("user_images", [])]
    bound = {iid for item in items for iid in item["query_image_ids"]}
    unbound = [iid for iid in attached if iid not in bound]
    if not items or unbound:
        key = "__query__"
        while key in {item["id"] for item in items}:
            key += "_"
        items.append({"id": key, "text_query": plan.get("query") or current.get("user", ""),
                      "visual_queries": [], "query_image_ids": unbound,
                      "source": "automatic_query_recall"})
    turns = {t["id"]: t for t in retriever.store.all("turn") if t["ordinal"] < current["ordinal"]}
    window = plan.get("time_window")
    allowed = set()
    for iid, im in graph["image"].items():
        turn = turns.get(im["turn_id"])
        if turn and (not window or window["basis"] != "observed" or
                     window["start"] <= turn["date"][:10] <= window["end"]):
            allowed.add(iid)
    if not allowed:
        return [], {"items": [], "always_on": True, "base_queries": base_queries,
                    "reason": "no_eligible_historical_images", "caption_index": False}
    visual_text = getattr(retriever.emb, "visual_text", retriever.emb.text)
    image_vectors = {}
    for a in current["user_images"]:
        stored = retriever.store.get("image_cache", a["id"]) or retriever.store.get("query_image", a["id"])
        if stored:
            image_vectors[a["id"]] = stored["vector"]
    settings = retriever.settings
    shown = max(settings.visual_k * 4, 1)          # per-channel rows kept in the trace, not a cut
    best = lambda rows: sorted(rows.values(), key=lambda r: (-r["score"], r["image_id"]))[:shown]
    ranked_items, details = [], []
    for item in items:
        pixel_queries = list(dict.fromkeys(base_queries + item["visual_queries"]))
        context_queries = list(dict.fromkeys(base_queries + [item["text_query"]]))
        pixel_queries = [q for q in pixel_queries if q.strip()]
        context_queries = [q for q in context_queries if q.strip()]
        channels = {
            "pixel_text": image_scores(retriever.visual_index, retriever.visual_rows,
                                       visual_text(pixel_queries), allowed),
            "pixel_image": image_scores(retriever.visual_index, retriever.visual_rows,
                                        [image_vectors[i] for i in item["query_image_ids"] if i in image_vectors],
                                        allowed),
            "sending_context": image_scores(retriever.sending_index, retriever.sending_rows,
                                            retriever.emb.text(context_queries), allowed)}
        ranked = fuse({name: rows for name, rows in channels.items() if rows})
        ranked_items.append((item["id"], ranked))
        details.append({"id": item["id"], "query": item, "pixel_text_queries": pixel_queries,
                        "sending_text_queries": context_queries,
                        **{name: best(channels[name]) for name in CHANNELS}, "fused": ranked[:shown]})
    # Walk the fused rankings round-robin, so each comparison item stays represented and repeated
    # captions do not count as votes.
    selected, seen, positions = [], set(), [0] * len(ranked_items)
    while len(selected) < settings.visual_k:
        progress = False
        for i, (item_id, ranking) in enumerate(ranked_items):
            while positions[i] < len(ranking) and ranking[positions[i]]["image_id"] in seen:
                positions[i] += 1
            if positions[i] < len(ranking):
                row = ranking[positions[i]]
                positions[i] += 1
                seen.add(row["image_id"])
                progress = True
                selected.append({**row, "selected_for": item_id})
                if len(selected) >= settings.visual_k:
                    break
        if not progress:
            break
    return selected, {"items": details,
                      "fusion": "sum of per-channel z-scores over eligible images, round-robin items",
                      "eligible_images": len(allowed), "caption_index": False, "always_on": True,
                      "base_queries": base_queries}
