"""KG node admission is determined by facts, never by episodes or visual links."""


def fact_supported_entity_ids(graph):
    return {fact[key] for fact in graph["fact"].values()
            if fact.get("evidence") and
            all(fact.get(k) in graph["entity"] for k in ("subject_id", "object_id"))
            for key in ("subject_id", "object_id")}


def fact_support_errors(graph):
    supported = fact_supported_entity_ids(graph)
    errors = [{"kind": "entity_without_fact", "entity": eid}
              for eid in sorted(set(graph["entity"]) - supported)]
    for episode in graph["episode"].values():
        for binding in episode["bindings"]:
            if binding["entity_id"] not in supported:
                errors.append({"kind": "episode_entity_without_fact", "episode": episode["id"],
                               "entity": binding["entity_id"]})
    for link in graph["alignment"].values():
        if link["entity_id"] not in supported:
            errors.append({"kind": "alignment_entity_without_fact", "alignment": link["id"],
                           "entity": link["entity_id"]})
    return errors


def assert_fact_backed_graph(graph):
    errors = fact_support_errors(graph)
    if errors:
        raise ValueError(f"Fact-backed KG invariant failed ({len(errors)} errors): {errors[:3]}")
