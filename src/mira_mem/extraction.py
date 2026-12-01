"""Schema and provenance checks. Invalid claims are recorded and never accepted as facts."""
import copy
from collections import Counter
from .semantics import semantic_key, supported_assertion
from datetime import date
from .dataset import evidence_message
from .util import quote_spans, normalize
from .temporal import date_bounds
from .speakers import speaker_name


def validate_named_extraction(raw, turns, allowed, quote_sources=None, historical_graph=None):
    """Parse the current uniform-name protocol; the legacy ID parser stays explicit.

    Only fact endpoints declare entities. Bindings look up accepted endpoint or
    stored fact-backed names; they never allocate new KG nodes.
    """
    if not isinstance(raw, dict):
        raise ValueError("Extraction must be a JSON object with three arrays")
    for name in ("facts", "visual_mentions", "episodes"):
        if not isinstance(raw.get(name), list):
            raise ValueError(f"Missing extraction array: {name}")

    def name(value):
        return value.strip() if isinstance(value, str) and value.strip() else None

    def text_id(value):
        return value if isinstance(value, str) else None

    def reference(row):
        # An entity_id or entity catalog cannot override the stated name.
        return {"entity": {"name": name(row.get("entity_name"))}}

    adapted = {"facts": [], "visual_mentions": [], "episodes": []}
    for row in raw["facts"]:
        if not isinstance(row, dict):
            adapted["facts"].append(row)
            continue
        adapted["facts"].append({
            "subject": {"name": name(row.get("subject"))},
            "predicate": row.get("predicate"),
            "object": {"name": name(row.get("object"))},
            "source_text_id": text_id(row.get("source_text_id")),
            "valid_time": row.get("valid_time"),
        })
    for row in raw["visual_mentions"]:
        if not isinstance(row, dict):
            adapted["visual_mentions"].append(row)
            continue
        adapted["visual_mentions"].append({
            **reference(row), "concept": row.get("concept"),
            "source_text_id": text_id(row.get("source_text_id")),
            "candidate_image_ids": row.get("candidate_image_ids"),
            "identity_status": row.get("identity_status"),
        })
    for index, row in enumerate(raw["episodes"], 1):
        if not isinstance(row, dict):
            adapted["episodes"].append(row)
            continue
        refs = row.get("source_text_ids")
        bindings = row.get("bindings")
        adapted["episodes"].append({
            "id": f"episode_{index}", "type": "interaction",
            "description": row.get("description"),
            "source_text_ids": refs if isinstance(refs, list) and all(isinstance(q, str) for q in refs) else [],
            "bindings": [reference(b) if isinstance(b, dict) else b for b in bindings]
                        if isinstance(bindings, list) else bindings,
        })
    return validate_extraction(adapted, turns, allowed, quote_sources, historical_graph)


def missing_endpoint(row):
    """True when a fact record has no usable subject or object name (null, empty or not an object)."""
    if not isinstance(row, dict):
        return False
    for key in ("subject", "object"):
        value = row.get(key, row.get(key + "_id"))
        name = value.get("name") if isinstance(value, dict) else value
        if not isinstance(name, str) or not name.strip():
            return True
    return False


def validate_extraction(raw, turns, allowed, quote_sources=None, historical_graph=None):
    if not isinstance(raw, dict):
        raise ValueError("Extraction must be a JSON object with three arrays")
    for name in ("facts", "visual_mentions", "episodes"):
        if not isinstance(raw.get(name), list):
            raise ValueError(f"Missing extraction array: {name}")
    turn_map = {t["id"]: t for t in turns}
    raw = copy.deepcopy(raw)
    # Old saved responses remain readable, but this catalog cannot admit nodes.
    # Legacy prompts declared local IDs inside triple endpoints.
    raw.setdefault("entities", [])
    if not isinstance(raw["entities"], list):
        raise ValueError("Invalid legacy entities array")
    inline_entities = set()
    reserved_ids = {e.get("id") for e in raw["entities"]
                    if isinstance(e, dict) and isinstance(e.get("id"), str)}
    legacy_ids = set(reserved_ids)
    reserved_ids.update(endpoint["id"] for fact in raw["facts"] if isinstance(fact, dict)
                        for endpoint in (fact.get("subject"), fact.get("object"))
                        if isinstance(endpoint, dict) and isinstance(endpoint.get("id"), str))
    endpoint_variants = {}
    # IDs bind mentions/episodes within this response; names resolve across caches.
    # Legacy responses without endpoint IDs remain readable, ignoring old types.
    for fact in raw["facts"]:
        if not isinstance(fact, dict) or fact.get("source_text_id") not in (quote_sources or {}):
            continue
        for field in ("subject", "object"):
            endpoint = fact.get(field)
            if field in fact:
                fact.pop(field + "_id", None)
            if not isinstance(endpoint, dict) or not isinstance(endpoint.get("name"), str) or not endpoint["name"].strip():
                continue
            local_id = endpoint.get("id")
            if "id" in endpoint:
                if not isinstance(local_id, str) or not local_id.strip():
                    continue
                variants = endpoint_variants.setdefault(local_id, {})
                key = normalize(endpoint["name"])
                local_id = variants.get(key, local_id)
                existing = next((e for e in raw["entities"] if isinstance(e, dict)
                                 and e.get("id") == local_id), None)
                if existing is not None and normalize(existing.get("name", "")) != normalize(endpoint["name"]):
                    # Preserve explicit triple arguments; never merge unrelated
                    # entities just because the model reused a local ID.
                    existing, local_id = None, None
            else:
                existing = next((e for e in raw["entities"] if isinstance(e, dict)
                                 and isinstance(e.get("name"), str)
                                 and normalize(e["name"]) == normalize(endpoint["name"])), None)
            if existing is None:
                if local_id is None:
                    index = len(reserved_ids)
                    while f"inline_{index}" in reserved_ids:
                        index += 1
                    local_id = f"inline_{index}"
                reserved_ids.add(local_id)
                existing = {"name": endpoint["name"].strip(), "id": local_id, "source_text_ids": []}
                raw["entities"].append(existing)
                inline_entities.add(existing["id"])
            if "id" in endpoint:
                variants[key] = existing["id"]
            existing.setdefault("source_text_ids", []).append(fact["source_text_id"])
            fact[field + "_id"] = existing["id"]
            fact[field] = {"id": existing["id"], "name": existing["name"]}
    ambiguous_ids = {eid for eid, variants in endpoint_variants.items() if len(variants) > 1}
    # Legacy ID responses define each name once, then use its ID in later triples.
    # Resolve only explicitly declared IDs, never a guessed name or an automatically
    # generated repair ID. A definition alone still cannot admit a KG node.
    catalog = {e["id"]: e for e in raw["entities"]
               if isinstance(e, dict) and isinstance(e.get("id"), str)}
    for fact in raw["facts"]:
        if not isinstance(fact, dict) or fact.get("source_text_id") not in (quote_sources or {}):
            continue
        for field in ("subject", "object"):
            endpoint = fact.get(field)
            ref = (endpoint if isinstance(endpoint, str) else endpoint.get("id")
                   if isinstance(endpoint, dict) and "name" not in endpoint else None)
            if not isinstance(ref, str) or ref in ambiguous_ids:
                continue
            if ref not in endpoint_variants and ref not in legacy_ids:
                continue
            existing = catalog.get(ref)
            if existing is not None:
                fact[field + "_id"] = ref
                existing.setdefault("source_text_ids", []).append(fact["source_text_id"])
    # A role-qualified message ID has an unambiguous parent turn. This is syntax
    # normalization only; quotes and entity identities are never guessed.
    def turn_id(value):
        if isinstance(value, str) and value not in turn_map and value.rsplit(":", 1)[-1] in ("user", "assistant"):
            parent = value.rsplit(":", 1)[0]
            if parent in turn_map:
                return parent
        return value
    for kind in ("entities", "episodes"):
        for row in raw[kind]:
            if isinstance(row, dict) and "source_text_ids" in row:
                refs = row["source_text_ids"]
                if isinstance(refs, list) and refs and all(q in (quote_sources or {}) for q in refs):
                    row["source_turn_ids"] = sorted({quote_sources[q]["source_turn_id"] for q in refs})
                else:
                    row["source_turn_ids"] = []
            if isinstance(row, dict) and isinstance(row.get("source_turn_ids"), list):
                row["source_turn_ids"] = [turn_id(t) for t in row["source_turn_ids"]]
    for kind in ("facts", "visual_mentions"):
        for row in raw[kind]:
            if isinstance(row, dict):
                row["source_turn_id"] = turn_id(row.get("source_turn_id"))
    result = {name: [] for name in ("entities", "facts", "visual_mentions", "episodes")}
    issues = [{"kind": "conflicting_endpoint_id", "id": eid,
               "names": sorted(endpoint_variants[eid]),
               "reason": "Triple endpoints retained separately; ambiguous ID references rejected"}
              for eid in sorted(ambiguous_ids)]
    entities = {}
    for row in raw["entities"]:
        try:
            eid = row["id"]
            if not isinstance(eid, str) or not eid.strip() or eid in entities:
                raise ValueError("Invalid or duplicate entity ID")
            if not isinstance(row.get("name"), str) or not row["name"].strip():
                raise ValueError("Invalid entity name")
            tids = row.get("source_turn_ids")
            if not isinstance(tids, list) or not tids or any(t not in turn_map for t in tids):
                raise ValueError("Entity source outside current cache")
            item = {**row, "source_turn_ids": sorted(set(tids))}
            item.pop("label", None)  # Legacy categories never constrain entity identity.
            item.pop("historical_entity_id", None)  # Only the resolver can set this.
            entities[eid] = item
            result["entities"].append(item)
        except (KeyError, TypeError, ValueError) as exc:
            issues.append({"kind": "entity", "reason": str(exc), "record": row})

    def source(row):
        if row.get("source_text_id"):
            qid = row["source_text_id"]
            if qid not in (quote_sources or {}):
                raise ValueError("Unknown current-dialogue source_text_id")
            row = {**row, **quote_sources[qid]}
        tid = row.get("source_turn_id")
        if tid not in turn_map:
            raise ValueError("Source turn outside current cache")
        role, text = evidence_message(turn_map[tid], row.get("source_message_id"))
        quote = row.get("source_quote")
        spans = quote_spans(text, quote) if isinstance(quote, str) else []
        if not spans:
            raise ValueError("Quote is not an exact substring of the source message")
        return {"source_turn_id": tid, "source_message_id": row["source_message_id"],
                "source_quote": quote, "speaker": role, "speaker_name": speaker_name(turn_map[tid], role), "spans": spans,
                "observed_date": turn_map[tid]["date"], "date_precision": turn_map[tid]["date_precision"]}

    for row in raw["facts"]:
        try:
            if not isinstance(row, dict):
                raise ValueError("Invalid fact object")
            # Historical annotations remain readable; new extraction does not
            # require a taxonomy and relation names are merged exactly.
            semantic_key(row)
            if not supported_assertion(row):
                issues.append({"kind": "nonasserted_fact", "record": row})
                continue
            if row.get("source_text_id") not in (quote_sources or {}):
                # The model sometimes summarises read-only background or an earlier turn instead of
                # the current sentences. Such a fact has no current source, so it is dropped and
                # recorded; it must not fail the whole cache and stall the scenario.
                issues.append({"kind": "unsourced_fact", "record": row,
                               "reason": "source_text_id " + repr(row.get("source_text_id")) +
                                         " is not a current-interaction quote label"})
                continue
            if row.get("subject_id") not in entities or row.get("object_id") not in entities:
                raise ValueError("Unknown fact endpoint")
            if not isinstance(row.get("predicate"), str) or not row["predicate"].strip():
                raise ValueError("Empty fact predicate")
            if row["subject_id"] == row["object_id"] and row["predicate"].strip().lower() in ("has name", "is named", "is a", "has fur"):
                issues.append({"kind": "redundant_identity_fact", "record": row})
                continue
            evidence = source(row)
            time = row.get("valid_time")
            if time is not None:
                if not isinstance(time, dict):
                    raise ValueError("Invalid valid_time")
                for field in ("date", "start", "end"):
                    if time.get(field):
                        date_bounds(time[field])
                if not any(time.get(f) for f in ("date", "start", "end")):
                    time = None
                elif time.get("start") and time.get("end") and date_bounds(time["end"])[1] < date_bounds(time["start"])[0]:
                    raise ValueError("Reversed validity interval")
            result["facts"].append({**row, **evidence, "valid_time": time, "evidence": evidence})
            # Endpoints are necessarily present in the cited current turn.
            for eid in (row["subject_id"], row["object_id"]):
                entities[eid]["source_turn_ids"] = sorted(set(entities[eid]["source_turn_ids"] + [evidence["source_turn_id"]]))
        except (KeyError, TypeError, ValueError) as exc:
            issues.append({"kind": "fact", "reason": str(exc), "record": row})
    # Every new entity must be an endpoint of an accepted fact, regardless of
    # whether it came from a legacy catalog or an inline endpoint.
    validated_entities = dict(entities)
    used_endpoints = {f[key] for f in result["facts"] for key in ("subject_id", "object_id")}
    for eid in set(entities) - used_endpoints:
        issues.append({"kind": "entity_without_fact", "record": entities[eid]})
        entities.pop(eid, None)
    # Facts carry the authoritative provenance for their endpoint nodes.
    for eid, entity in entities.items():
        entity["source_turn_ids"] = sorted({f["source_turn_id"] for f in result["facts"]
                                           if eid in (f["subject_id"], f["object_id"])})
    historical_graph = historical_graph or {"entity": {}, "fact": {}}
    historical_supported = {f[key] for f in historical_graph["fact"].values() if f.get("evidence")
                            for key in ("subject_id", "object_id")}
    historical_index = {}
    for eid in historical_supported:
        entity = historical_graph["entity"].get(eid)
        if entity:
            for name in [entity["name"]] + entity.get("aliases", []):
                key = normalize(name)
                historical_index.setdefault(key, set()).add(eid)

    def resolve_reference(row):
        if "entity_id" in row:
            local_id = row.get("entity_id")
            if isinstance(local_id, str) and local_id in ambiguous_ids:
                raise ValueError("Entity ID is ambiguous across differently named fact endpoints")
            if isinstance(local_id, str) and local_id in entities:
                return local_id
            raise ValueError("Entity ID does not reference an accepted fact endpoint")
        # Historical names (and saved legacy references) cannot create nodes.
        ref = row.get("entity")
        if not isinstance(ref, dict) or not isinstance(ref.get("name"), str) or not ref["name"].strip():
            raise ValueError("Entity reference needs a fact endpoint ID or a stored entity name")
        key = normalize(ref["name"])
        matches = [eid for eid, e in entities.items()
                   if normalize(e["name"]) == key]
        if len(matches) == 1:
            return matches[0]
        historical_ids = historical_index.get(key, set())
        if matches or len(historical_ids) != 1:
            raise ValueError("Entity reference has no unambiguous fact-backed endpoint")
        canonical_id = next(iter(historical_ids))
        existing = next((eid for eid, e in entities.items()
                         if e.get("historical_entity_id") == canonical_id), None)
        if existing:
            return existing
        index = len(entities)
        while f"history_{index}" in validated_entities or f"history_{index}" in entities:
            index += 1
        eid = f"history_{index}"
        previous = historical_graph["entity"][canonical_id]
        entities[eid] = {"id": eid, "name": previous["name"],
                         "source_turn_ids": [], "historical_entity_id": canonical_id}
        return eid
    for row in raw["visual_mentions"]:
        try:
            if not isinstance(row, dict):
                raise ValueError("Invalid visual mention object")
            evidence = source(row)
            row = {**row, **evidence}
            if not isinstance(row.get("concept"), str) or not row["concept"].strip():
                raise ValueError("Empty visual concept")
            if row.get("identity_status") not in ("supported", "uncertain"):
                issues.append({"kind": "unconfirmed_image_identity", "record": copy.deepcopy(row)})
                row["identity_status"] = "uncertain"
            ids = row.get("candidate_image_ids")
            if not isinstance(ids, list) or any(not isinstance(x, str) for x in ids):
                raise ValueError("Invalid candidate image IDs")
            valid = allowed.get(row["source_turn_id"], [])
            illegal = [iid for iid in ids if iid not in valid]
            if illegal:
                issues.append({"kind": "illegal_image_candidates", "ids": illegal, "record": row})
            row = {**row, "candidate_image_ids": list(dict.fromkeys(iid for iid in ids if iid in valid)),
                   "evidence": evidence}
            row["entity_id"] = resolve_reference(row)
            row.pop("entity", None)
            result["visual_mentions"].append(row)
            entity = entities[row["entity_id"]]
            entity["source_turn_ids"] = sorted(set(entity["source_turn_ids"] + [row["source_turn_id"]]))
        except (KeyError, TypeError, ValueError) as exc:
            issues.append({"kind": "visual_mention", "reason": str(exc), "record": row})
    seen_episodes = set()
    for row in raw["episodes"]:
        try:
            if not isinstance(row, dict):
                raise ValueError("Invalid episode object")
            if not isinstance(row.get("id"), str) or row["id"] in seen_episodes:
                raise ValueError("Invalid or duplicate episode ID")
            if not all(isinstance(row.get(k), str) and row[k].strip() for k in ("type", "description")):
                raise ValueError("Invalid episode text")
            tids = row.get("source_turn_ids", [])
            if not tids or any(t not in turn_map for t in tids):
                raise ValueError("Episode source outside current cache")
            bindings = row.get("bindings", [])
            if not isinstance(bindings, list):
                raise ValueError("Invalid bindings")
            good = []
            for binding in bindings:
                try:
                    if not isinstance(binding, dict):
                        raise ValueError("Invalid binding")
                    eid = resolve_reference(binding)
                except ValueError as exc:
                    issues.append({"kind": "episode_binding", "reason": str(exc), "record": binding})
                    continue
                entities[eid]["source_turn_ids"] = sorted(set(entities[eid]["source_turn_ids"] + tids))
                good.append({"entity_id": eid,
                             "role": str(binding.get("role") or "participant"), "membership_source": "llm"})
            result["episodes"].append({**row, "bindings": good})
            seen_episodes.add(row["id"])
        except (KeyError, TypeError, ValueError) as exc:
            issues.append({"kind": "episode", "reason": str(exc), "record": row})
    result["issues"] = issues
    result["entities"] = list(entities.values())
    declared_entities = [row for row in raw["entities"] if isinstance(row, dict) and row.get("id") not in inline_entities]
    if declared_entities and not validated_entities:
        raise ValueError("All emitted entities failed validation; refusing an empty graph commit")
    fact_issues = [issue for issue in issues if issue["kind"] == "fact"]
    if fact_issues and not result["facts"]:
        # The reasons go into the retry prompt; without them the model repeats the same output.
        # No rejected record is quoted: showing one makes the model copy the invalid pattern.
        reasons = Counter(issue["reason"] for issue in fact_issues)
        hint = ""
        if any("source_text_id" in issue["reason"] for issue in fact_issues):
            hint = (' Cite each fact with the bracketed quote label printed above its sentence, e.g. '
                    '[TEXT_004] means "source_text_id": "TEXT_004"; turn ids such as D2:21 and '
                    'message ids are not quote labels.')
        elif all(missing_endpoint(issue["record"]) for issue in fact_issues):
            # Seen on reflective/advice-only caches: whole sentences in the predicate, object left null.
            hint = (" Every rejected fact lacks a named subject or object. Write each statement as a short "
                    "predicate linking two named endpoints taken from the text, e.g. "
                    "{\"subject\":\"Nora\",\"predicate\":\"might repair\",\"object\":\"Nora's bicycle\"}; "
                    "never put a whole sentence in the predicate and leave the object null.")
        raise ValueError("All emitted facts failed validation; refusing an empty graph commit. Fact errors: "
                         + "; ".join(f"{reason} ({count})" for reason, count in reasons.most_common(3))
                         + "." + hint)
    return result

