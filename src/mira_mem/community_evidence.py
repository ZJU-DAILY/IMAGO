"""Exact Background display edges from the memory snapshot used for retrieval.

This module performs no model work and never changes the selected community.
"""
from echo.graph import build, community_associations


def build_topology(graph, turns, commits):
    """Use ECHO's native adjacency without loading its unused visual feature arrays."""
    return build({**{kind: graph[kind] for kind in ("entity", "fact", "episode")},
                  "image": {}, "alignment": {},
                  "turn": {row["id"]: row for row in turns},
                  "commit": {row["id"]: row for row in commits}})


def selected_indices(topology, community):
    """Resolve stable typed IDs; a bad snapshot must not silently drop nodes or edges."""
    index = {(topology.kind(i), topology.ref(i)["id"]): i for i in range(topology.n_nodes)}
    selected = set()
    for node in community:
        ref = (node.get("kind"), node.get("id"))
        if ref not in index:
            raise ValueError(f"Background community node is absent from this memory snapshot: {ref}")
        if index[ref] in selected:
            raise ValueError(f"Background community contains a duplicate node: {ref}")
        selected.add(index[ref])
    return selected


def community_edges(graph, community, *, topology=None, recorded_associations=()):
    """Every selected factual edge and exact group membership, with no invented links.

    Live requests pass the same-revision topology. The recorded association fallback
    remains available for callers displaying an already-frozen historical trace.
    """
    if topology is not None:
        associations = community_associations(topology, selected_indices(topology, community))
    else:
        associations = list(recorded_associations)
    entities = {node["id"] for node in community if node["kind"] == "entity"}
    edges = []
    for fact in graph["fact"].values():
        if (fact["subject_id"] not in entities or fact["object_id"] not in entities
                or fact["subject_id"] == fact["object_id"]):
            continue
        relation = (graph.get("relation", {}).get(fact.get("relation_id"), {}).get("name")
                    or fact.get("predicate") or "")
        edges.append({"id": fact["id"], "subject": fact["subject_id"], "object": fact["object_id"],
                      "relation": relation, "text": fact["text"],
                      "observed": min((ev.get("observed_date") or "" for ev in fact["evidence"]), default=""),
                      "valid_time": fact.get("valid_time")})
    return edges + associations
