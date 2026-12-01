"""Simplify a planner hypergraph against the memory's episode structure.

The planner can emit overlapping edges whose vertices never occur in one episode. HSGM must
bind every edge's vertices into the members of one data episode, so such edges force the search
to map vertices to the wrong entities. This module removes duplicate/nested edges and splits an
infeasible edge into the largest feasible subsets before matching.
"""
import numpy as np

GROUND_THRESHOLD = 0.70
FALLBACK_THRESHOLD = 0.50
CANDIDATE_MARGIN = 0.05


def _candidates(vertices, entities, emb):
    ids = list(entities)
    if not vertices or not ids:
        return {}, {}
    vectors = np.asarray(emb.text([v["text"] for v in vertices]), dtype=np.float32)
    matrix = np.asarray([entities[e]["vector"] for e in ids], dtype=np.float32)
    vectors = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    matrix = matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
    sims = vectors @ matrix.T
    candidates, scores = {}, {}
    for i, vertex in enumerate(vertices):
        row = sims[i]
        best = float(row.max())
        cut = max(GROUND_THRESHOLD, best - CANDIDATE_MARGIN)
        chosen = {ids[j] for j in np.flatnonzero(row >= cut)}
        if not chosen and best >= FALLBACK_THRESHOLD:
            chosen = {ids[int(row.argmax())]}
        candidates[vertex["id"]] = chosen
        scores[vertex["id"]] = float(row.max())
    return candidates, scores


def _members(episodes):
    return {eid: {b["entity_id"] for b in episode.get("bindings", []) if b.get("entity_id")}
            for eid, episode in episodes.items()}


def _feasible(group, candidates, members):
    if len(group) <= 1:
        return True
    for episode_members in members.values():
        options = [candidates.get(vid, set()) & episode_members for vid in group]
        if any(not option for option in options):
            continue
        match = {}

        def assign(i, seen):
            for entity in options[i]:
                if entity in seen:
                    continue
                seen.add(entity)
                if entity not in match or assign(match[entity], seen):
                    match[entity] = i
                    return True
            return False

        if all(assign(i, set()) for i in range(len(group))):
            return True
    return False


def _split(group, candidates, members, scores):
    pending = [list(group)]
    out = []
    while pending:
        part = pending.pop(0)
        if _feasible(part, candidates, members):
            out.append(part)
            continue
        ordered = sorted(part, key=lambda vid: scores.get(vid, 0.0))
        done = False
        for drop in ordered:
            rest = [vid for vid in part if vid != drop]
            if rest and _feasible(rest, candidates, members):
                out.append(rest)
                pending.insert(0, [drop])
                done = True
                break
        if not done:
            out.extend([[vid] for vid in part])
    return out


def simplify_plan(plan, entities, episodes, emb):
    """Return (simplified_plan, report). The plan's vertices are unchanged."""
    vertices, edges = plan.get("vertices", []), plan.get("hyperedges", [])
    if not vertices or not edges or not entities or not episodes:
        return plan, {"original": [e.get("vertices", []) for e in edges],
                      "simplified": [e.get("vertices", []) for e in edges],
                      "split": [], "dropped": []}
    candidates, scores = _candidates(vertices, entities, emb)
    members = _members(episodes)
    text = {v["id"]: v["text"] for v in vertices}
    built, split_report = [], []
    for edge in edges:
        group = [vid for vid in edge.get("vertices", []) if vid in text]
        if not group:
            continue
        for part in _split(group, candidates, members, scores):
            edge_text = edge.get("text", "") if part == group else " and ".join(text[vid] for vid in part)
            built.append((part, edge_text, edge.get("id")))
            if part != group:
                split_report.append({"edge": edge.get("id"), "from": group, "to": part})

    seen, deduped = set(), []
    for part, edge_text, source in built:
        key = tuple(sorted(part))
        if key in seen:
            continue
        seen.add(key)
        deduped.append((part, edge_text, source))
    edge_sets = [set(part) for part, _, _ in deduped]
    kept, dropped = [], []
    for i, (part, edge_text, source) in enumerate(deduped):
        if any(edge_sets[i] < other for j, other in enumerate(edge_sets) if i != j):
            dropped.append({"edge": source, "vertices": part})
            continue
        kept.append((part, edge_text, source))

    covered = {vid for part, _, _ in kept for vid in part}
    for vertex in vertices:
        if vertex["id"] not in covered:
            kept.append(([vertex["id"]], vertex["text"], None))

    new_edges = [{"id": f"h{i}", "text": edge_text, "vertices": part}
                 for i, (part, edge_text, _) in enumerate(kept, 1)]
    report = {"original": [e.get("vertices", []) for e in edges],
              "simplified": [e["vertices"] for e in new_edges],
              "split": split_report, "dropped": dropped}
    return {**plan, "hyperedges": new_edges}, report
