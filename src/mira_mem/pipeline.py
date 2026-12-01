"""Incremental replay and online QA share the same visibility and commit protocol."""
import copy
import time
from .context import (QA_CONTEXT_VERSION, render_extraction, qa_context, qa_parts,
                      factual_source_blocks, label_factual_parts, session_pending, interaction_cache,
                      session_cache_images, referenced_images)
from .dataset import user_view, check_source_turn, check_replay_prefix
from .extraction import validate_named_extraction
from .graph import merge_extraction, repair_coverage
from .prompts import CHAT_READER, CONSOLE_READER, EXTRACTOR, READER
from .util import stable_id, estimate_tokens, round_text
from .answers import (AnswerPreview, parse_answer, parse_console_reply, expand_image_ids, ANSWER_PROTOCOL,
                      CHAT_PROTOCOL, CONSOLE_PROTOCOL)
from .retrieval import RETRIEVAL_VERSION
from .prompts import PLANNER
from .invariants import assert_fact_backed_graph
from .corrections import VERSION as CORRECTIONS_VERSION, READER_RULES, confirmed_corrections, select_corrections

# Entity vectors drive entity resolution; these kinds' vectors are only ever rewritten, never read.
GRAPH_VECTORS_UNUSED_BY_MERGE = ("relation", "fact", "episode")


class MemorySystem:
    def __init__(self, store, gateway, emb, images, retriever, settings):
        self.store, self.gateway, self.emb = store, gateway, emb
        self.images, self.retriever, self.settings = images, retriever, settings
        # A closed topic cache is committed synchronously, unless a service sets `committer(turn_ids,
        # reason)` to commit it later; `committing()` then names the pending turns it has taken over.
        self.committer = None
        self.committing = set

    def _extract(self, cache_id, turns, prompt, manifest, historical_graph=None):
        """Retry invalid output twice against the same original source, never weaken validation."""
        problem = None
        if historical_graph is None:
            historical_graph = self.store.graph(without_vectors=GRAPH_VECTORS_UNUSED_BY_MERGE)
        for attempt in range(3):
            system = EXTRACTOR
            raw = None
            try:
                # A retry sends the complete original request again, never the previous error:
                # feeding a rejected shape back invites the model to copy it.
                raw = self.gateway.complete("extraction", system, prompt, fresh=True)
                extraction = validate_named_extraction(raw, turns, manifest["allowed_images"],
                                                 manifest["quote_sources"], historical_graph)
            except ValueError as exc:
                problem = str(exc)
                identifier = stable_id("extraction_attempt", cache_id, system, prompt)
                self.store.put("extraction_attempt", identifier, {
                    "id": identifier, "cache_id": cache_id, "attempt": attempt + 1,
                    "status": "invalid", "error": problem, "raw": raw,
                    "system_prompt": system})
                if attempt == 2:
                    raise ValueError("Extraction failed validation after 3 attempts: " + problem) from exc
                continue
            self.store.put("extraction", cache_id, {"id": cache_id, "raw": raw,
                           "validated": extraction, "attempts": attempt + 1,
                           "system_prompt": system})
            return raw, extraction, attempt + 1

    def flush(self, reason="explicit", turns=None):
        """Extract and commit one cache: the given pending turns, by default the whole pending cache."""
        turns = self.store.pending() if turns is None else turns
        if not turns:
            return None
        cache_id = stable_id("cache", self.store.scenario, [t["id"] for t in turns])
        traces = {t["id"]: self.store.get("trace", t["id"]) for t in turns}
        prompt, manifest = render_extraction(turns, traces, self.store, self.settings)
        manifest.update({"id": cache_id, "prompt": prompt, "system_prompt": EXTRACTOR, "flush_reason": reason})
        self.store.put("prompt", cache_id, manifest)
        started = time.perf_counter()
        try:
            # One graph load serves validation and merging (the writer lock excludes other writers).
            # Relation, fact and episode vectors are never read by the merge, so they are not decoded;
            # images are read on demand (this cache's attachments here, alignment candidates from the
            # descriptor cache). Only rows recorded in `changed` are published, each with a vector.
            graph = self.store.graph(without_vectors=GRAPH_VECTORS_UNUSED_BY_MERGE, skip=("image",))
            raw, extraction, extraction_attempts = self._extract(cache_id, turns, prompt, manifest, graph)
            changed = {}
            for turn in turns:
                for attachment in turn["user_images"] + turn["assistant_images"]:
                    iid = attachment["id"]
                    if iid not in graph["image"]:
                        # A published descriptor equals its cache entry, so re-publishing it is a no-op.
                        graph["image"][iid] = copy.deepcopy(self.store.get("image", iid)
                                                            or self.store.get("image_cache", iid))
                        changed.setdefault("image", set()).add(iid)
            mapping, episode_ids, merges = merge_extraction(graph, extraction, self.emb, self.settings, cache_id,
                                                            changed=changed)
            coverage = repair_coverage(graph, extraction, mapping, episode_ids, turns, cache_id)
            # Coverage repair edits only this cache's episodes, including fallbacks it appends.
            changed.setdefault("episode", set()).update(episode_ids)
            descriptions = [graph["episode"][eid]["description"] for eid in episode_ids]
            for eid, vector in zip(episode_ids, self.emb.text(descriptions)):
                graph["episode"][eid]["vector"] = vector.tolist()
            for mention in extraction["visual_mentions"]:
                self.images.align(graph, mention, mapping[mention["entity_id"]], cache_id, changed=changed)
            assert_fact_backed_graph(graph)
            result = self.store.commit_graph(graph, cache_id, turns, {
                "reason": reason, "estimated_cache_tokens": sum(estimate_tokens(round_text(t)) for t in turns),
                "prompt_manifest": {k: v for k, v in manifest.items() if k not in ("prompt", "system_prompt")},
                "entity_mapping": mapping, "entity_merges": merges, "coverage": coverage,
                "validation_issues": extraction["issues"], "extraction_attempts": extraction_attempts,
                "seconds": round(time.perf_counter() - started, 3)}, changed=changed)
            # Graph publish precedes descriptor cache refresh. Reconciled on restart.
            for iid in sorted(changed.get("image", ())):
                self.store.put("image_cache", iid, graph["image"][iid])
            return result
        except Exception as exc:
            self.store.put("failure", cache_id, {"id": cache_id, "stage": "flush",
                                               "error_type": type(exc).__name__, "reason": str(exc)[:500]})
            raise

    def prepare(self, current, answering=False):
        if current.get("scenario", self.store.scenario) != self.store.scenario:
            raise ValueError("Current interaction belongs to another scenario")
        if any(t["ordinal"] >= current["ordinal"] for t in self.store.all("turn")):
            raise ValueError("Current interaction must follow the stored history; "
                             "past queries require a historical graph snapshot.")
        for attachment in current["user_images"]:
            if current.get("evaluation_query"):
                self.images.ensure_query(attachment)
            else:
                self.images.ensure(attachment)
        pending = session_pending(current, self.store.pending())
        echo = answering and self.settings.echo_enabled
        corrections = confirmed_corrections(self.store) if answering else []
        prepared_key = stable_id("prepared_snapshot_v2", user_view(current),
                                current.get("evaluation_query", False), self.store.revision, pending,
                                RETRIEVAL_VERSION, PLANNER, READER, QA_CONTEXT_VERSION,
                                getattr(self.gateway, "model", None), getattr(self.gateway, "url", None),
                                getattr(self.emb, "version", "unknown"),
                                getattr(getattr(self.emb, "clip", None), "version", None),
                                self.settings.to_dict(), CORRECTIONS_VERSION, corrections,
                                *([self.retriever.echo.version] if echo else []))
        existing = self.store.get("prepared", prepared_key)
        if existing:
            if existing["query"] != current["user"]:
                raise ValueError("A prepared turn ID cannot change its user message")
            return existing
        trace = self.retriever.retrieve(current, pending, answering=answering)
        trace["qa_context_version"] = QA_CONTEXT_VERSION
        trace["query_session_id"] = current.get("session_id")
        cache = interaction_cache(current, trace, pending)
        if cache:
            trace["interaction_cache"] = cache
        cached_images = session_cache_images(current, trace, pending)
        if cached_images:
            trace["session_cache_images"] = cached_images
        if corrections:
            trace["confirmed_corrections"] = select_corrections(corrections, trace)
        trace["qa_context"] = qa_context(current, trace, pending, trace["current_image_views"])
        trace["qa_parts"] = qa_parts(current, trace, pending, trace["current_image_views"])
        self.store.put("prepared", prepared_key, trace, immutable=True)
        return trace

    def append_completed(self, turn, trace):
        previous = self.store.get("turn", turn["id"])
        if previous:
            check_source_turn(previous, turn)
            return
        for attachment in turn["assistant_images"]:
            self.images.ensure(attachment)
        turn = copy.deepcopy(turn)
        turn["image_views"] = self.images.visible([a["id"] for a in turn["user_images"] + turn["assistant_images"]])
        # The open cache: pending turns that no committer has taken over yet.
        taken = self.committing()
        cache = [p for p in self.store.pending() if p["id"] not in taken]
        reasons = self.flush_reasons(cache, turn)
        if reasons:
            self.close_cache(cache, "+".join(reasons))
            cache = []
        self.store.append_turn(turn, trace)
        cache.append(self.store.get("turn", turn["id"]))
        if sum(estimate_tokens(round_text(p)) for p in cache) >= self.settings.cache_tokens:
            self.close_cache(cache, "capacity")

    def flush_reasons(self, cache, turn):
        """Why the open cache must be committed before `turn` joins: capacity, topic shift, new session."""
        reasons = []
        if cache:
            if sum(estimate_tokens(round_text(p)) for p in cache + [turn]) > self.settings.cache_tokens:
                reasons.append("capacity")
            recent = cache[-self.settings.topic_window:]
            vectors = self.emb.text([round_text(turn)] + [round_text(p) for p in recent])
            if float((vectors[1:] @ vectors[0]).max()) < self.settings.topic_threshold:
                reasons.append("topic")
            if turn["session_id"] != cache[-1]["session_id"]:
                reasons.append("session_boundary")
        return reasons

    def close_cache(self, turns, reason):
        if self.committer is None:
            self.flush(reason, turns)
        else:
            self.committer([t["id"] for t in turns], reason)

    def replay(self, turns, limit=None, finish=True, progress=None):
        chosen = turns[:limit] if limit is not None else turns
        check_replay_prefix(self.store.all("turn"), chosen)
        # Complete any interrupted flush before reading a later interaction.
        failures = self.store.all("failure")
        if self.store.pending() and failures and not self.store.get("commit", failures[-1]["id"]):
            self.flush("resume_failed_flush")
        for turn in chosen:
            if self.store.get("turn", turn["id"]):
                continue
            current = user_view(turn)
            trace = self.prepare(current)
            self.append_completed(turn, trace)
            if progress:
                progress({"turn": turn["id"], "revision": self.store.revision,
                          "facts_retrieved": len(trace["facts"]), "visual_hits": len(trace["visual_hits"]),
                          "pending_rounds": len(self.store.pending()), "retrieval_seconds": trace["seconds"]})
        if finish:
            self.flush("replay_end")

    def answer(self, current, persist=False, conversational=False, evidence_reporting=False, on_delta=None,
               reader_prompt=None):
        """Console usage reports are opt-in; the evaluation and plain chat protocols do not carry them."""
        if evidence_reporting and not conversational:
            raise ValueError("Evidence reporting requires a conversational reply")
        trace = self.prepare(current, answering=True)
        prompt, protocol = ((CHAT_READER, CHAT_PROTOCOL) if conversational
                            else (reader_prompt or READER, ANSWER_PROTOCOL))
        parts, presented = trace["qa_parts"], []
        if evidence_reporting:
            prompt, protocol = CONSOLE_READER, CONSOLE_PROTOCOL
            parts, presented = label_factual_parts(parts, factual_source_blocks(trace.get("background", [])))
        if trace.get("confirmed_corrections"):
            prompt += READER_RULES
        if on_delta is not None and evidence_reporting:
            preview = AnswerPreview(on_delta)
            raw = self.gateway.stream("reader", prompt, parts, json_output=False, on_chunk=preview.feed)
        elif on_delta is not None:
            raw = self.gateway.stream("reader", prompt, parts, json_output=False, on_chunk=on_delta)
        else:
            raw = self.gateway.complete("reader", prompt, parts, json_output=False)
        # Save even malformed output before parsing; never retry with another LLM call.
        record = {"id": current["id"], "raw_output": raw, "protocol": protocol}
        self.store.put("reader_output", current["id"], record)
        if conversational and not raw.strip():
            raise ValueError("Reader returned an empty reply")
        answer = raw.strip() if conversational else parse_answer(raw)
        extra = {}
        if not conversational:
            # An answer field naming a remembered image by its suffix gets the full shown ID.
            uploads = {a["id"] for a in current.get("user_images", [])}
            shown = [iid for iid in referenced_images(parts) if iid not in uploads]
            expanded = expand_image_ids(answer, shown)
            if expanded != answer:
                extra["unexpanded_answer"], answer = answer, expanded
        if evidence_reporting:
            answer, used = parse_console_reply(raw, presented)
            trace = {**trace, "used_factual_ids": used, "presented_factual_ids": presented}
        trace = {**trace, **extra, "reader_output": raw, "parsed_answer": answer, "answer_protocol": protocol}
        if persist:
            turn = {**current, "assistant": answer if evidence_reporting else raw, "assistant_images": []}
            self.append_completed(turn, trace)
        return answer, trace

