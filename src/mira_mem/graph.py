"""ATOM-style entity resolution, exact relation names and episode coverage repair."""
from collections import defaultdict
from datetime import date
import numpy as np
from .semantics import semantic_key
from .index import CosineIndex
from .temporal import date_bounds
from .util import normalize, stable_id, canonical_json
from .invariants import fact_supported_entity_ids


def mark(changed, kind, key):
    if changed is not None:
        changed.setdefault(kind, set()).add(key)


def merge_extraction(graph, extraction, emb, settings, cache_id, changed=None):
    """Merge one validated extraction into `graph` in place. `changed` ({kind: IDs}), when given,
    collects every entity, relation, fact and episode row written. Entity vectors must be loaded;
    relation, fact and episode vectors are not read (new and touched rows get fresh vectors)."""
    mapping, merge_log = {}, []
    endpoints = {f[key] for f in extraction["facts"] for key in ("subject_id", "object_id")}
    supported_history = fact_supported_entity_ids(graph)
    rows = {row["id"]: row for row in extraction["entities"]}
    if len(rows) != len(extraction["entities"]) or not endpoints <= rows.keys():
        raise ValueError("Invalid fact endpoint catalog")
    for row in rows.values():
        historical_id = row.get("historical_entity_id")
        if historical_id is not None:
            if historical_id not in supported_history:
                raise ValueError("Historical entity has no fact support")
        elif row["id"] not in endpoints:
            raise ValueError("Cannot admit an entity without an accepted fact")
    index = CosineIndex()
    exact_entities = {}
    for eid, row in graph["entity"].items():
        index.upsert([(eid, row["vector"])])
        for name in [row["name"]] + row.get("aliases", []):
            exact_entities[normalize(name)] = row
    new_rows = [row for row in rows.values() if not row.get("historical_entity_id")]
    vectors = emb.text([x["name"] for x in new_rows])
    for row, vector in zip(new_rows, vectors):
        exact = exact_entities.get(normalize(row["name"]))
        score = 1.0 if exact else None
        target = exact
        if target is None and index.ids:
            best_id, similarity = index.search([vector], 1)[0][0]
            if similarity >= settings.entity_threshold:
                target, score = graph["entity"][best_id], similarity
        if target is None:
            eid = stable_id("entity", row["name"].casefold(), cache_id, row["id"])
            target = {"id": eid, "name": row["name"], "aliases": [],
                      "vector": vector.tolist(), "source_turn_ids": [], "source_cache_ids": []}
            graph["entity"][eid] = target
            index.upsert([(eid, vector)])
        elif row["name"] not in target["aliases"] and row["name"] != target["name"]:
            target["aliases"].append(row["name"])
        target["source_turn_ids"] = sorted(set(target["source_turn_ids"] + row["source_turn_ids"]))
        target["source_cache_ids"] = sorted(set(target["source_cache_ids"] + [cache_id]))
        mapping[row["id"]] = target["id"]
        mark(changed, "entity", target["id"])
        exact_entities[normalize(row["name"])] = target
        merge_log.append({"local_id": row["id"], "name": row["name"], "canonical_id": target["id"],
                          "canonical_name": target["name"], "similarity": score, "exact": exact is not None})

    for row in rows.values():
        if not row.get("historical_entity_id"):
            continue
        target = graph["entity"][row["historical_entity_id"]]
        target["source_turn_ids"] = sorted(set(target.get("source_turn_ids", []) + row["source_turn_ids"]))
        target["source_cache_ids"] = sorted(set(target.get("source_cache_ids", []) + [cache_id]))
        mapping[row["id"]] = target["id"]
        mark(changed, "entity", target["id"])
        merge_log.append({"local_id": row["id"], "name": row["name"], "canonical_id": target["id"],
                          "canonical_name": target["name"], "similarity": 1.0, "exact": True,
                          "historical_reference": True})

    merge_fact_relations(graph, extraction["facts"], mapping, emb, settings, cache_id, changed=changed)
    episode_ids = []
    for row in extraction["episodes"]:
        eid = stable_id("episode", cache_id, row["id"])
        bindings = {}
        for b in row["bindings"]:
            cid = mapping[b["entity_id"]]
            bindings.setdefault(cid, {**b, "entity_id": cid})
        graph["episode"][eid] = {**row, "id": eid, "bindings": list(bindings.values()),
                                "cache_id": cache_id, "fallback": False}
        episode_ids.append(eid)
        mark(changed, "episode", eid)
    return mapping, episode_ids, merge_log


def merge_fact_relations(graph, facts, mapping, emb, settings, cache_id, policy="exact", changed=None):
    """Shared production relation path; alternate policies support controlled ablation.

    atom: exact names, then cosine with no semantic gate (our ATOM-style adaptation).
    semantic: experimental ordered-scope gate, then cosine.
    exact: production default, normalized names only, independent of scope labels.
    Entity mapping, facts, timestamps and evidence are supplied unchanged.
    """
    if policy not in {"atom", "semantic", "exact"}:
        raise ValueError("Unknown relation merge policy")
    decisions = []
    touched_facts = {}
    predicates = list(dict.fromkeys((f["predicate"], semantic_key(f) if policy == "semantic" else None) for f in facts))
    relation_map = {}
    relation_indexes = defaultdict(CosineIndex)
    exact_relations = {}
    for rid, relation in graph["relation"].items():
        modes = semantic_key(relation) if policy == "semantic" else None
        exact_relations[(normalize(relation["name"]), modes)] = relation
        if policy == "atom" or (policy == "semantic" and modes is not None):
            relation_indexes[modes].upsert([(rid, relation["vector"])])
    for (name, modes), vector in zip(predicates, emb.text([p[0] for p in predicates])):
        index = relation_indexes[modes]
        match = exact_relations.get((normalize(name), modes))
        matched_by, score = ("exact", 1.0) if match is not None else ("new", None)
        if match is None and policy != "exact" and (policy != "semantic" or modes is not None) and index.ids:
            best_id, similarity = index.search([vector], 1)[0][0]
            if similarity >= settings.relation_threshold:
                match = graph["relation"][best_id]
                matched_by, score = "similarity", similarity
        if match is None:
            rid = stable_id("relation", normalize(name), modes)
            match = {"id": rid, "name": name, "vector": vector.tolist(),
                     "semantic_operators": list(modes) if modes is not None else None}
            graph["relation"][rid] = match
            mark(changed, "relation", rid)
            if policy != "exact":
                index.upsert([(rid, vector)])
        exact_relations[(normalize(name), modes)] = match
        relation_map[(name, modes)] = match
        decisions.append({"predicate": name, "operators": list(modes) if modes is not None else None,
                          "canonical_predicate": match["name"], "relation_id": match["id"],
                          "matched_by": matched_by, "similarity": score, "cache_id": cache_id})
    for fact in facts:
        s, o = mapping[fact["subject_id"]], mapping[fact["object_id"]]
        modes = semantic_key(fact)
        relation = relation_map[(fact["predicate"], modes if policy == "semantic" else None)]
        fid = stable_id("fact", s, relation["id"], o, fact["valid_time"])
        text = f"{graph['entity'][s]['name']} {relation['name']} {graph['entity'][o]['name']}"
        if modes:
            text += " [semantic scope, outer to inner: " + " > ".join(modes) + "]"
        item = graph["fact"].setdefault(fid, {"id": fid, "subject_id": s, "object_id": o,
            "relation_id": relation["id"], "predicate": relation["name"], "text": text,
            # Placeholder only: every touched fact receives its sentence vector below.
            "valid_time": fact["valid_time"], "evidence": [], "vector": relation.get("vector"),
            "semantic_operators": list(modes) if modes is not None else None})
        touched_facts[fid] = item
        mark(changed, "fact", fid)
        evidence = {**fact["evidence"], "assertion_type": fact.get("assertion_type", "asserted"),
                    "extraction_cache_id": cache_id, "original_predicate": fact["predicate"],
                    "semantic_operators": list(modes) if modes is not None else None}
        if canonical_json(evidence) not in {canonical_json(x) for x in item["evidence"]}:
            item["evidence"].append(evidence)
    for item, vector in zip(touched_facts.values(), emb.text([f["text"] for f in touched_facts.values()])):
        item["vector"] = vector.tolist()
    return decisions


def _active_fact(fact, when):
    valid = fact.get("valid_time") or {}
    if valid.get("date"):
        lo, hi = date_bounds(valid["date"])
        return lo <= when <= hi
    if valid.get("start") and date_bounds(valid["start"])[0] > when:
        return False
    if valid.get("end") and date_bounds(valid["end"])[1] < when:
        return False
    return True


def repair_coverage(graph, extraction, mapping, episode_ids, turns, cache_id):
    # Freeze original membership; newly assigned entities never cast votes.
    frozen = {eid: {b["entity_id"] for b in graph["episode"][eid]["bindings"]} for eid in episode_ids}
    stats = {"target_memberships": 0, "llm_covered": 0, "vote_added": 0, "fallback_added": 0, "decisions": []}
    targets = defaultdict(set)
    for entity in extraction["entities"]:
        for tid in entity["source_turn_ids"]:
            targets[tid].add(mapping[entity["id"]])
    adjacency = defaultdict(lambda: defaultdict(list))
    for fact in graph["fact"].values():
        s, o = fact["subject_id"], fact["object_id"]
        if s != o:
            adjacency[s][o].append(fact)
            adjacency[o][s].append(fact)

    def fallback(turn):
        eid = stable_id("episode_fallback", cache_id, turn["id"])
        if eid not in graph["episode"]:
            graph["episode"][eid] = {"id": eid, "type": "interaction_context",
                "description": (turn["user"] or turn["assistant"] or
                    "Interaction containing images " + ", ".join(
                        a["id"] for a in turn["user_images"] + turn["assistant_images"])),
                "source_turn_ids": [turn["id"]],
                "bindings": [], "cache_id": cache_id, "fallback": True}
            episode_ids.append(eid)
        return graph["episode"][eid]

    had_no_episodes = not episode_ids
    for turn in turns:
        tid = turn["id"]
        candidates = [eid for eid in frozen if tid in graph["episode"][eid]["source_turn_ids"]]
        covered = set().union(*(frozen[e] for e in candidates)) if candidates else set()
        missing = targets[tid] - covered
        stats["target_memberships"] += len(targets[tid])
        stats["llm_covered"] += len(targets[tid] & covered)
        if had_no_episodes and not missing:
            fallback(turn)
        for entity in sorted(missing):
            votes, support = defaultdict(float), {}
            for neighbor, facts in adjacency[entity].items():
                active = [f for f in facts if _active_fact(f, turn["date"])]
                assigned = [eid for eid in candidates if neighbor in frozen[eid]]
                if not active or not assigned:
                    continue
                support[neighbor] = [f["id"] for f in active]
                for eid in assigned:
                    votes[eid] += 1 / len(assigned)
            ranked = sorted(votes, key=lambda eid: (-votes[eid], eid))
            winner = ranked[0] if ranked and (len(ranked) == 1 or votes[ranked[0]] - votes[ranked[1]] > 1e-9) else None
            if winner:
                episode = graph["episode"][winner]
                source = "tkg_neighbor_vote"
                stats["vote_added"] += 1
            else:
                episode = fallback(turn)
                source = "deterministic_fallback"
                stats["fallback_added"] += 1
            if entity not in {b["entity_id"] for b in episode["bindings"]}:
                episode["bindings"].append({"entity_id": entity, "role": "participant", "membership_source": source})
            stats["decisions"].append({"entity_id": entity, "source_turn_id": tid,
                                      "episode_id": episode["id"], "membership_source": source,
                                      "votes": dict(votes), "supporting_neighbors": support})
    for turn in turns:
        covered = {b["entity_id"] for eid in episode_ids
                   if turn["id"] in graph["episode"][eid]["source_turn_ids"]
                   for b in graph["episode"][eid]["bindings"]}
        if targets[turn["id"]] - covered:
            raise AssertionError("Episode coverage is incomplete")
    return stats

