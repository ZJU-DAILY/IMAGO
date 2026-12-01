"""Full provenance interactions and interleaved original images for QA."""
import json
import re
from .util import estimate_tokens, stable_id
from .speakers import speaker_name, dialogue_message

QA_CONTEXT_VERSION = "timeline-v1"
SESSION_CACHE_HEADER = "CURRENT SESSION INTERACTION CACHE (completed turns; original messages):"


def session_pending(current, pending):
    """Uncommitted context belongs to one chat, including batches still being committed."""
    session = current.get("session_id")
    if not session:
        return []
    rows = [turn for turn in pending if turn.get("session_id") == session]
    if any(turn["ordinal"] >= current["ordinal"] for turn in rows):
        raise ValueError("Session cache contains a current/future interaction")
    return sorted(rows, key=lambda turn: (turn["ordinal"], turn["id"]))


def interaction_cache(current, trace, pending):
    """Separate short-term context; retrieved originals take precedence on overlap."""
    retrieved = {s["turn_id"] for s in trace.get("background", [])
                 + (trace.get("echo") or {}).get("background", [])}
    rows = [turn for turn in session_pending(current, pending) if turn["id"] not in retrieved]
    if not rows:
        return None
    return {"session_id": current["session_id"], "turns": [make_snippet(turn) for turn in rows],
            "images": [image for turn in rows for image in turn["user_images"] + turn["assistant_images"]]}


def session_cache_images(current, trace, pending):
    """Keep cached originals even when retrieval already supplied their dialogue text."""
    retrieved = {s["turn_id"]: s for s in trace.get("background", [])
                 + (trace.get("echo") or {}).get("background", [])}
    return [image for turn in session_pending(current, pending)
            for image in (retrieved[turn["id"]].get("attachments", []) if turn["id"] in retrieved
                          else turn["user_images"] + turn["assistant_images"])]


def make_snippet(turn, settings=None, evidence=None, images=None):
    messages = [{**dialogue_message(turn, role),
                 "span": [0, len(turn[role])]} for role in ("user", "assistant")]
    return {"id": stable_id("snippet", turn["key"], messages), "turn_id": turn["id"],
            "session_id": turn.get("session_id"), "date_precision": turn.get("date_precision", "day"),
            "date": turn["date"], "ordinal": turn["ordinal"], "messages": messages,
            "attachments": turn["user_images"] + turn["assistant_images"],
            "images": turn.get("image_views", []) if images is None else images}


def snippet_text(snippet, counter=None):
    """Read-only background text. With a counter, sentences get [BG_###] ids that are visibly
    different from the [TEXT_###] ids of the current interactions, so a model cannot mistake
    background sentences for extractable text and continue the TEXT numbering."""
    lines = [f"ORIGINAL TURN {snippet['turn_id']} DATE {snippet['date']}"]
    for message in snippet["messages"]:
        label = message.get("speaker") or f"{message['role'].upper()} ({message['id']})"
        if counter is None:
            lines.append(f"{label}: {message['text']}")
            continue
        lines.append(f"{label}:")
        for part in re.finditer(r"\S.*?(?:[.!?](?=\s|$)|$)", message["text"], re.S):
            counter[0] += 1
            lines.append(f"[BG_{counter[0]:03d}] {part.group()}")
    return "\n".join(lines)


def image_text(view):
    objects = "; ".join(f"{v} x {k}" for k, v in view["grounded_objects"].items()) or "(none grounded)"
    return (f"IMAGE {view['id']} version={view['version']} origin={view['origin_turn']} role={view['role']}\n"
            f"caption: {view['caption']}\ngrounded_objects: {objects}")


def interaction_header(turn, current=False):
    tid = turn.get("turn_id", turn.get("id"))
    return (f"{'CURRENT ' if current else ''}INTERACTION {tid} DATE {turn['date']} "
            f"SESSION {turn.get('session_id') or 'unknown'} ORDER {turn['ordinal']} "
            f"DATE_PRECISION {turn.get('date_precision', 'day')}")


def message_text(message, attachments):
    markers = " ".join(f"[IMAGE {a['id']}]" for a in attachments)
    label = message.get("speaker") or f"{message['role'].upper()} ({message['id']})"
    return (f"{label}: {message['text']}" +
            (f"\n{markers}" if markers else ""))


def planner_parts(current, pending, current_views):
    """Same interaction/message format as QA evidence. Cache images are text-only."""
    pending = session_pending(current, pending)
    parts = ([{"type": "text", "text": "RECENT COMPLETED INTERACTIONS (short-term context):"}]
             if pending else [])
    for turn in pending:
        if turn["ordinal"] >= current["ordinal"]:
            raise ValueError("Planner history contains a current/future interaction")
        parts.append({"type": "text", "text": interaction_header(turn)})
        for role in ("user", "assistant"):
            attachments = turn.get(role + "_images", [])
            parts.append({"type": "text", "text": message_text(
                dialogue_message(turn, role), attachments)})
            for view in turn.get("image_views", []):
                if view["role"] == role:
                    parts.append({"type": "text", "text": image_text(view)})
    parts.append({"type": "text", "text": interaction_header(current, current=True)})
    parts.append({"type": "text", "text": message_text(
        dialogue_message(current, "user"), current["user_images"])})
    views = {v["id"]: v for v in current_views}
    for attachment in current["user_images"]:
        if attachment["id"] in views:
            parts.append({"type": "text", "text": image_text(views[attachment["id"]])})
        parts.append({"type": "text", "text": "CURRENT QUERY IMAGE " + attachment["id"]})
        parts.append({"type": "image", "image_id": attachment["id"], "path": attachment["path"]})
    return parts


def provenance_context(store, provenance, current, graph):
    """Add one complete predecessor/successor, stopping at session boundaries."""
    foreign_cache = {t["id"] for t in store.pending()
                     if t.get("session_id") != current.get("session_id")}
    turns = sorted((t for t in store.all("turn") if t["ordinal"] < current["ordinal"]),
                   key=lambda t: (t["ordinal"], t["id"]))
    positions = {t["id"]: i for i, t in enumerate(turns)}
    expanded = {tid: list(reasons) for tid, reasons in provenance.items()
                if tid in positions and tid not in foreign_cache}
    for tid in list(expanded):
        pos = positions[tid]
        for adjacent in (pos - 1, pos + 1):
            if 0 <= adjacent < len(turns):
                if turns[adjacent].get("session_id") != turns[pos].get("session_id"):
                    continue
                neighbor = turns[adjacent]["id"]
                if neighbor in foreign_cache:
                    continue
                reason = {"kind": "neighbor", "anchor_turn": tid,
                          "direction": "before" if adjacent < pos else "after"}
                expanded.setdefault(neighbor, [])
                if reason not in expanded[neighbor]:
                    expanded[neighbor].append(reason)
    views = {}
    from .vision import image_view
    for descriptor in graph["image"].values():
        views.setdefault(descriptor["turn_id"], []).append(image_view(descriptor))
    background = [make_snippet(t, images=views.get(t["id"], t.get("image_views", [])))
                  for t in turns if t["id"] in expanded]
    return background, expanded


def echo_context(store, turn_ids, current, graph):
    """ECHO's community turns as complete original interactions, with the original images sent in them."""
    foreign_cache = {t["id"] for t in store.pending()
                     if t.get("session_id") != current.get("session_id")}
    wanted = set(turn_ids) - foreign_cache
    turns = sorted((t for t in store.all("turn") if t["id"] in wanted and t["ordinal"] < current["ordinal"]),
                   key=lambda t: (t["ordinal"], t["id"]))
    views = {}
    from .vision import image_view
    for descriptor in graph["image"].values():
        views.setdefault(descriptor["turn_id"], []).append(image_view(descriptor))
    background = [make_snippet(t, images=views.get(t["id"], t.get("image_views", []))) for t in turns]
    images = [{k: graph["image"][a["id"]][k] for k in ("id", "key", "path", "turn_id", "role")}
              for t in turns for a in t["user_images"] + t["assistant_images"] if a["id"] in graph["image"]]
    return background, images


def render_extraction(turns, traces, store, settings):
    histories, image_registry, allowed = {}, {}, {}
    manifest = {"history_definitions": {}, "image_definitions": {}, "dropped_background": [],
                "history_tokens": 0, "target_turns": [t["id"] for t in turns], "quote_sources": {}}
    background_ids = [0]
    target_ids, preceding = {t["id"] for t in turns}, set()
    blocks = [f"SCENARIO {store.scenario}\nCURRENT INTERACTIONS (chronological):"]

    def render_image(view, tid):
        iid = view["id"]
        if iid in image_registry:
            return f"IMAGE_REF {iid} (expanded at {image_registry[iid]})"
        image_registry[iid] = tid
        manifest["image_definitions"][iid] = {"at_turn": tid, "version": view["version"]}
        return image_text(view)

    for turn in turns:
        tid = turn["id"]
        block = [f"\nINTERACTION {tid} DATE {turn['date']}"]
        for role in ("user", "assistant"):
            # No message/turn ids here: the only citation the extractor may use is the
            # [TEXT_###] label printed below on each sentence.
            block.append(f"{speaker_name(turn, role)}:")
            for part in re.finditer(r"\S.*?(?:[.!?](?=\s|$)|$)", turn[role], re.S):
                qid = f"TEXT_{len(manifest['quote_sources']) + 1:03d}"
                manifest["quote_sources"][qid] = {"source_turn_id": tid,
                    "source_message_id": f"{tid}:{role}", "source_quote": part.group()}
                block.append(f"[{qid}] {part.group()}")
        allowed[tid] = set()
        for view in turn.get("image_views", []):
            block.append(render_image(view, tid))
            allowed[tid].add(view["id"])
        trace = traces.get(tid) or {}
        backgrounds = list(trace.get("background", []))
        known = {s["turn_id"] for s in backgrounds}
        for pid in trace.get("pending_turn_ids", []):
            if pid in preceding:
                block.append(f"PENDING_REF INTERACTION {pid}")
            elif pid not in target_ids and pid not in known:
                prior = store.get("turn", pid)
                if prior:
                    backgrounds.append(make_snippet(prior))
                    known.add(pid)
        block.append("<BACKGROUND_READ_ONLY>")
        for snippet in backgrounds:
            if snippet["turn_id"] in target_ids:
                block.append(f"BACKGROUND_REF INTERACTION {snippet['turn_id']}")
            else:
                sid = snippet["id"]
                if sid in histories:
                    block.append(f"BACKGROUND_REF {histories[sid]['ref']} (expanded at {histories[sid]['at_turn']})")
                else:
                    ref = f"H{len(histories) + 1:04d}"
                    histories[sid] = {"ref": ref, "at_turn": tid}
                    manifest["history_definitions"][ref] = {"snippet_id": sid, "at_turn": tid}
                    text = snippet_text(snippet, background_ids)
                    manifest["history_tokens"] += estimate_tokens(text)
                    block.append(f"{ref} [FULL]\n{text}")
            for view in snippet.get("images", []):
                block.append(render_image(view, tid))
                allowed[tid].add(view["id"])
        for view in trace.get("retrieved_image_views", []):
            block.append(render_image(view, tid))
            allowed[tid].add(view["id"])
        for view in trace.get("pending_image_views", []):
            if view["origin_turn"] in preceding:
                block.append(render_image(view, tid))
                allowed[tid].add(view["id"])
        block.extend(["</BACKGROUND_READ_ONLY>", "ALLOWED_IMAGES: " + json.dumps(sorted(allowed[tid]))])
        blocks.append("\n".join(block))
        preceding.add(tid)
    blocks.append("\nEXTRACTION TARGETS ONLY: " + json.dumps(manifest["target_turns"]))
    prompt = "\n".join(blocks)
    manifest["allowed_images"] = {k: sorted(v) for k, v in allowed.items()}
    manifest["estimated_tokens"] = estimate_tokens(prompt)
    return prompt, manifest


def timeline_roles(trace):
    """Tag of each timeline interaction: "" for a retrieval anchor (fact or image), "context" for a
    neighbour kept for continuity, "background" for an ECHO-only interaction."""
    roles = {}
    for tid, reasons in (trace.get("expanded_provenance") or {}).items():
        roles[tid] = "context" if reasons and all(r.get("kind") == "neighbor" for r in reasons) else ""
    for snippet in (trace.get("echo") or {}).get("background", []):
        roles.setdefault(snippet["turn_id"], "background")
    return roles


def matched_quotes(trace, limit=3):
    """Exact original sentences behind the retrieved facts, per source interaction (fact order)."""
    quotes = {}
    for fact in trace.get("facts", []):
        for ev in fact.get("evidence", []):
            quote = ev.get("source_quote")
            if isinstance(quote, str) and quote.strip():
                rows = quotes.setdefault(ev["source_turn_id"], [])
                if quote not in rows and len(rows) < limit:
                    rows.append(quote)
    return quotes


def timeline_header(snippet, tag=""):
    """Compact per-interaction line; the date and session also open each timeline group."""
    precision = snippet.get("date_precision", "day")
    return (f"INTERACTION {snippet['turn_id']} DATE {snippet['date']}"
            + (f" DATE_PRECISION {precision}" if precision != "day" else "") + (f" ({tag})" if tag else ""))


def timeline_group(snippet):
    return f"\n--- {snippet['date']} · session {snippet.get('session_id') or 'unknown'} ---"


def quote_line(quote):
    return f'★ "{quote}"'


TIMELINE_HEADER = ("MEMORY TIMELINE (original interactions in date order; ★ quotes the sentence retrieval matched; "
                   "(context) marks a neighbouring interaction, (background) a related earlier topic):")


def qa_parts(current, trace, pending, current_images=None):
    """Reader input in the layout of the trace's QA context version.

    timeline-v1, the layout prepare() records: one dated timeline of the retrieved and ECHO originals,
    then this session's uncommitted context and the current input; every remembered image is sent
    as pixels. Other versions keep their recorded layout, so saved packets stay reproducible and
    auditable."""
    timeline = trace.get("qa_context_version") == "timeline-v1"
    parts, placed = [], set()
    echo = trace.get("echo") or {}
    cache = interaction_cache(current, trace, pending)
    remembered = trace.get("retrieved_images", []) + echo.get("images", [])
    selected = {a["id"]: a for a in session_cache_images(current, trace, pending) + remembered}
    interactions = {s["turn_id"]: s for s in trace.get("background", [])}
    # ECHO turns never repeat an interaction: in the timeline they are tagged (background); older
    # layouts give them their own section.
    related = [s for s in echo.get("background", []) if s["turn_id"] not in interactions]
    roles, quotes = timeline_roles(trace), matched_quotes(trace)
    question_label = timeline or trace.get("qa_context_version") == "session-cache-v3-question-image"

    def text(value):
        parts.append({"type": "text", "text": value})

    def photo(attachment, question=False):
        iid = attachment["id"]
        if iid in placed:
            text(f"IMAGE_REF {iid} (original image shown earlier)")
            return
        # The current message's own picture is what "this picture" or "the provided image" means;
        # remembered photos keep their source interaction so the two are never confused.
        text(question_image_header(iid) if question
             else f"ORIGINAL IMAGE {iid} | sent in {attachment['turn_id']}:{attachment['role']}")
        parts.append({"type": "image", "image_id": iid, "path": attachment["path"],
                      "origin_turn": attachment["turn_id"], "role": attachment["role"]})
        placed.add(iid)

    def messages(snippet):
        for message in snippet["messages"]:
            attachments = [a for a in snippet.get("attachments", []) if a["role"] == message["role"]]
            text(message_text(message, attachments))
            for attachment in attachments:
                if attachment["id"] in selected:
                    photo(selected[attachment["id"]])

    def dialogue(snippets):
        for snippet in sorted(snippets, key=lambda s: (s["ordinal"], s["turn_id"])):
            text("\n" + interaction_header(snippet))
            messages(snippet)

    if timeline:
        text(TIMELINE_HEADER)
        group = None
        for snippet in sorted(list(interactions.values()) + related, key=lambda s: (s["ordinal"], s["turn_id"])):
            if (snippet["date"], snippet.get("session_id")) != group:
                group = (snippet["date"], snippet.get("session_id"))
                text(timeline_group(snippet))
            text(timeline_header(snippet, roles.get(snippet["turn_id"], "")))
            for quote in quotes.get(snippet["turn_id"], []):
                text(quote_line(quote))
            messages(snippet)
    else:
        if related:
            text("RELATED BACKGROUND DIALOGUE (earlier interactions on the topic; original messages):")
            dialogue(related)
        text(("\n" if related else "") + "RAW DIALOGUE (chronological; original messages):")
        dialogue(interactions.values())
    if cache:
        text(SESSION_CACHE_HEADER)
        dialogue(cache["turns"])
    if set(selected) - placed:
        raise ValueError(f"Retrieved images lack provenance interactions: {sorted(set(selected) - placed)}")
    if trace.get("confirmed_corrections"):
        from .corrections import correction_part
        parts.append(correction_part(trace["confirmed_corrections"]))
    text("\n" + interaction_header(current, current=True))
    text(message_text(dialogue_message(current, "user"),
                      current['user_images']))
    for attachment in current["user_images"]:
        photo(attachment, question=question_label)
    return parts


def question_image_header(image_id):
    return f"QUESTION IMAGE {image_id} | attached to the current question"


def referenced_images(parts):
    """Every image the Reader input refers to, as pixels or as an [IMAGE id] marker, with the interaction that
    sent it, in order of appearance."""
    images, turn = {}, None
    for part in parts:
        if part["type"] == "image":
            images.setdefault(part["image_id"], part.get("origin_turn"))
            continue
        for line in part["text"].splitlines():
            header = re.match(r"(?:CURRENT )?INTERACTION (\S+) DATE ", line)
            turn = header.group(1) if header else turn
            for iid in re.findall(r"\[IMAGE ([^\]\s]+)\]", line):
                images.setdefault(iid, turn)
    return images


def qa_context(current, trace, pending, current_images=None):
    return "\n".join(p["text"] if p["type"] == "text" else f"[ORIGINAL IMAGE {p['image_id']}]"
                     for p in qa_parts(current, trace, pending, current_images))


def factual_source_blocks(snippets):
    """Stable console card IDs, independent of Reader usage and retrieval ranking."""
    ordered = sorted(snippets, key=lambda s: (s["date"], s.get("session_id") or "", s["ordinal"]))
    blocks, previous = [], None
    for snippet in ordered:
        if (previous is None or previous.get("session_id") != snippet.get("session_id")
                or previous["ordinal"] + 1 != snippet["ordinal"]):
            blocks.append({"id": f"F{len(blocks) + 1}", "turn_ids": []})
        blocks[-1]["turn_ids"].append(snippet["turn_id"])
        previous = snippet
    return blocks


def label_factual_parts(parts, blocks):
    """Label original interactions in a console-only copy, preserving image order and bytes.

    Prepared QA input stays immutable and evaluation never receives console labels. Only blocks
    actually present in that prepared input may be reported by the Reader as used evidence.
    """
    headers = {tid: block["id"] for block in blocks for tid in block["turn_ids"]}
    result, presented = [], set()
    for part in parts:
        value = part.get("text", "")
        match = re.match(r"\s*INTERACTION (\S+) DATE ", value) if part["type"] == "text" else None
        bid = headers.get(match.group(1)) if match else None
        if bid:
            result.append({**part, "text": f"\nFACTUAL SOURCE {bid}\n{value.lstrip()}"})
            presented.add(bid)
        else:
            result.append(part)
    return result, [block["id"] for block in blocks if block["id"] in presented]

