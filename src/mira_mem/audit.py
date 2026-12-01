"""Deterministic integrity checks; these are not semantic accuracy scores."""
from collections import Counter, defaultdict
from .util import quote_spans, write_json
from .speakers import dialogue_message, speaker_name
from .context import message_text
from .invariants import fact_support_errors, fact_supported_entity_ids


# Context layouts a stored trace may carry. The session-cache layouts differ in whether the current
# message's images are labelled QUESTION IMAGE; the timeline layout merges retrieved and ECHO
# interactions into one dated timeline with the same session cache.
SESSION_CACHE_VERSIONS = {"session-cache-v2", "session-cache-v3-question-image", "timeline-v1"}
TIMELINE_VERSIONS = {"timeline-v1"}
QA_CONTEXT_VERSIONS = {None, "retrieved-sources-only-v1"} | SESSION_CACHE_VERSIONS


def session_cache_errors(trace, current, turns):
    """Validate the session cache against original turns, independently of packet construction."""
    if trace.get("qa_context_version") not in SESSION_CACHE_VERSIONS:
        return []
    errors = []
    session = current.get("session_id")
    if trace.get("query_session_id") != session:
        errors.append("query session differs from current interaction")
    pending = trace.get("pending_turn_ids", [])
    if not isinstance(pending, list) or any(not isinstance(tid, str) for tid in pending):
        return errors + ["invalid pending interaction ids"]
    if len(pending) != len(set(pending)):
        errors.append("duplicate pending interaction")
    for tid in pending:
        turn = turns.get(tid)
        if not turn or turn.get("ordinal", current["ordinal"]) >= current["ordinal"]:
            errors.append("pending interaction is missing or not before current interaction")
        elif not session or turn.get("session_id") != session:
            errors.append("pending interaction belongs to another session")
    retrieved = {s["turn_id"] for s in trace.get("background", [])}
    retrieved.update(s["turn_id"] for s in (trace.get("echo") or {}).get("background", []))
    expected = sorted((turns[tid] for tid in pending if tid in turns and tid not in retrieved),
                      key=lambda turn: (turn["ordinal"], turn["id"]))
    all_pending = sorted((turns[tid] for tid in pending if tid in turns),
                         key=lambda turn: (turn["ordinal"], turn["id"]))
    pending_images = [a for turn in all_pending for a in turn["user_images"] + turn["assistant_images"]]
    if "session_cache_images" in trace:
        if not trace["session_cache_images"]:
            errors.append("empty session cache images must be omitted")
        elif trace["session_cache_images"] != pending_images:
            errors.append("session cache images differ from original pending attachments")
    elif any(turn["id"] in retrieved and (turn["user_images"] or turn["assistant_images"])
             for turn in all_pending):
        errors.append("missing session cache images for a retrieved pending interaction")
    cache = trace.get("interaction_cache")
    if not isinstance(cache, dict) or not cache.get("turns"):
        if "interaction_cache" in trace:
            errors.append("empty interaction cache must be omitted")
        if expected:
            errors.append("missing current-session interaction cache")
        return errors
    if cache.get("session_id") != session or not session:
        errors.append("interaction cache belongs to another session")
    snippets = cache["turns"]
    if not isinstance(snippets, list) or any(not isinstance(s, dict) for s in snippets):
        return errors + ["invalid interaction cache turns"]
    if [s.get("turn_id") for s in snippets] != [t["id"] for t in expected]:
        errors.append("interaction cache differs from pending interactions minus retrieved sources")
    images = []
    for snippet in snippets:
        turn = turns.get(snippet.get("turn_id"))
        if not turn:
            errors.append("interaction cache source is missing")
            continue
        if (not session or turn.get("session_id") != session
                or turn["ordinal"] >= current["ordinal"]):
            errors.append("interaction cache source is outside current session history")
        if any(snippet.get(key) != turn.get(key) for key in ("session_id", "date", "ordinal")):
            errors.append("interaction cache source metadata was changed")
        if snippet.get("date_precision", "day") != turn.get("date_precision", "day"):
            errors.append("interaction cache source date precision was changed")
        messages = [{**dialogue_message(turn, role), "span": [0, len(turn[role])]}
                    for role in ("user", "assistant")]
        if snippet.get("messages") != messages:
            errors.append("interaction cache source messages were cropped or changed")
        attachments = turn["user_images"] + turn["assistant_images"]
        if snippet.get("attachments", []) != attachments:
            errors.append("interaction cache source attachments were changed")
        images.extend(attachments)
    if cache.get("images", []) != images:
        errors.append("interaction cache images differ from original attachments")
    return errors


def audit_store(store):
    errors = []
    turns = {t["id"]: t for t in store.all("turn")}
    traces = store.all("trace")
    # Integrity checks never read embeddings; skip decoding them.
    graph = store.graph(without_vectors=("entity", "relation", "fact", "episode"))
    errors.extend(fact_support_errors(graph))
    for trace in traces:
        current = turns[trace["id"]]
        pi = trace["planner_input"]
        if isinstance(pi, list):
            text = [p["text"] for p in pi if p["type"] == "text"]
            marker = f"CURRENT INTERACTION {current['id']} "
            start = next((i for i, t in enumerate(text) if t.startswith(marker)), len(text))
            current_text = text[start:]
            expected = message_text(dialogue_message(current, "user"), current["user_images"])
            forbidden = [f"ASSISTANT ({current['id']}:assistant):"]
            if current.get("speakers"):
                forbidden.append(speaker_name(current, "assistant") + ":")
                if trace.get("speakers") != current["speakers"]:
                    errors.append({"kind": "speaker_identity", "turn": current["id"]})
            if (expected not in current_text or
                any(t.startswith(tuple(forbidden)) for t in current_text)):
                errors.append({"kind": "current_answer_visibility", "turn": current["id"]})
            image_ids = [p.get("image_id") for p in pi if p["type"] == "image"]
            if image_ids != [a["id"] for a in current["user_images"]]:
                errors.append({"kind": "planner_image_scope", "turn": current["id"]})
            previous_rows = [{"id": tid} for tid in trace["pending_turn_ids"]]
        else:
            if pi["current_user"] != current["user"] or "assistant" in pi:
                errors.append({"kind": "current_answer_visibility", "turn": current["id"]})
            previous_rows = pi["pending_interactions"]
        for previous in previous_rows:
            if previous["id"] not in turns or turns[previous["id"]]["ordinal"] >= current["ordinal"]:
                errors.append({"kind": "future_pending", "turn": current["id"]})
        echo = trace.get("echo") or {}
        for snippet in trace["background"] + echo.get("background", []):
            if snippet["turn_id"] not in turns or turns[snippet["turn_id"]]["ordinal"] >= current["ordinal"]:
                errors.append({"kind": "future_background", "turn": current["id"]})
            if snippet["turn_id"] not in turns:
                continue
            for m in snippet["messages"]:
                original = turns[snippet["turn_id"]][m["role"]]
                lo, hi = m["span"]
                if original[lo:hi] != m["text"]:
                    errors.append({"kind": "modified_snippet", "turn": current["id"]})
        context_version = trace.get("qa_context_version")
        if context_version is None:  # No recorded layout: every pending interaction was injected.
            for pid in trace["pending_turn_ids"]:
                if turns[pid]["user"] not in trace["qa_context"] or turns[pid]["assistant"] not in trace["qa_context"]:
                    errors.append({"kind": "missing_pending_qa", "turn": current["id"], "pending": pid})
        elif context_version not in QA_CONTEXT_VERSIONS:
            errors.append({"kind": "unknown_qa_context_version", "turn": current["id"]})
        errors.extend({"kind": "session_cache", "turn": current["id"], "reason": reason}
                      for reason in session_cache_errors(trace, current, turns))
        # Only an answered turn with echo_enabled may execute ECHO, and only for the route it requested;
        # without seeds ECHO falls back to the fact branch.
        executed = trace["executed_route"]
        if trace["echo_called"] != (executed != "fact") or (
                executed != "fact" and (executed != trace["requested_route"] or echo.get("status") != "ok")):
            errors.append({"kind": "route_execution", "turn": current["id"]})
        if executed == "context" and (trace["facts"] or trace["visual_hits"]):
            errors.append({"kind": "context_route_fact_evidence", "turn": current["id"]})
    evidence_count = 0
    for fact in graph["fact"].values():
        if fact["subject_id"] not in graph["entity"] or fact["object_id"] not in graph["entity"]:
            errors.append({"kind": "dangling_fact", "fact": fact["id"]})
        for ev in fact["evidence"]:
            evidence_count += 1
            turn = turns.get(ev["source_turn_id"])
            if not turn or ev["source_message_id"] != f"{turn['id']}:{ev['speaker']}" or not quote_spans(turn[ev["speaker"]], ev["source_quote"]):
                errors.append({"kind": "invalid_fact_source", "fact": fact["id"]})
            elif ev.get("speaker_name") and ev["speaker_name"] != speaker_name(turn, ev["speaker"]):
                errors.append({"kind": "invalid_fact_speaker", "fact": fact["id"]})
    for link in graph["alignment"].values():
        image = graph["image"].get(link["image_id"], {})
        if link["entity_id"] not in graph["entity"] or link["crop_id"] not in {c["id"] for c in image.get("crops", [])}:
            errors.append({"kind": "dangling_alignment", "alignment": link["id"]})
    for image in graph["image"].values():
        crops = {c["id"]: c for c in image["crops"]}
        for crop in crops.values():
            current, seen = crop, set()
            while current["parent_id"] != image["root_id"]:
                if current["id"] in seen or current["parent_id"] not in crops:
                    errors.append({"kind": "invalid_crop_tree", "crop": crop["id"]})
                    break
                seen.add(current["id"])
                current = crops[current["parent_id"]]
    call_types = Counter()
    usage = defaultdict(int)
    for call in store.call_log():
        call_types[call["kind"]] += 1
        for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
            usage[k] += call.get("usage", {}).get(k, 0)
    commits = store.all("commit")
    validation_issues = Counter(issue["kind"] for commit in commits
                                for issue in commit.get("validation_issues", []))
    coverage = {k: sum(c["coverage"][k] for c in commits)
                for k in ("target_memberships", "llm_covered", "vote_added", "fallback_added")}
    merge_examples = [m for c in commits for m in c["entity_merges"] if m["similarity"] is not None and not m["exact"]]
    decisions = list(graph["decision"].values())
    report = {"scenario": store.scenario, "revision": store.revision, "completed_rounds": len(turns),
              "sessions": sorted({t["session_id"] for t in turns.values()}), "retrieval_traces": len(traces),
              "pending_rounds": len(store.pending()), "counts": {k: len(v) for k, v in graph.items()},
              "crops": sum(len(d["crops"]) for d in graph["image"].values()),
              "fact_evidence_records": evidence_count, "integrity_errors": errors,
              "fact_supported_entities": len(fact_supported_entity_ids(graph)),
              "validation_issues": dict(validation_issues),
              "coverage": coverage, "call_counts": dict(call_types), "usage": dict(usage),
              "alignment_status": dict(Counter(d["status"] for d in decisions)),
              "historical_alignment_decisions": sum(d.get("historical_image", False) for d in decisions),
              "accepted_historical_alignments": sum(d.get("historical_image", False) and d["status"] == "accepted" for d in decisions),
              "reused_crop_decisions": sum(bool(d.get("reused_crop_ids")) for d in decisions),
              "approximate_entity_merges": merge_examples, "runtime": store.meta("runtime", {}),
              "settings": store.meta("settings", {}),
              "note": "Integrity and execution metrics only; no claim of benchmark accuracy."}
    write_json(store.directory / "audit.json", report)
    return report

