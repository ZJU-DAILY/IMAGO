"""Parse an explicit answer field; explanations remain available for audit/UI."""
import contextlib
import json
import re

# The Reader writes Evidence and Reasoning before its final Answer line; image IDs it shortened
# are written in their full shown form.
ANSWER_PROTOCOL = "answer-line-v2"
CHAT_PROTOCOL = "conversation-v1"           # the whole reply is the answer (CHAT_READER)
CONSOLE_PROTOCOL = "conversation-evidence-v1"  # MIRA console only; assistant history stores answer


def parse_answer(raw):
    # Accept plain or Markdown-bold field labels, but never search mid-sentence.
    # A leading "The" is a common model slip ("The Answer: ...").
    pattern = r"^[ \t]*(?:\*\*)?(?:The[ \t]+)?Answer(?:\*\*)?[ \t]*:(?:\*\*)?[ \t]*(.*?)[ \t]*$"
    matches = list(re.finditer(pattern, raw, flags=re.MULTILINE | re.IGNORECASE))
    stripped = raw.strip()
    # The evaluation protocol also accepts a bare "Not mentioned." without the field label.
    if not matches and stripped.lower().rstrip(".") == "not mentioned" and len(stripped) <= 32:
        return "Not mentioned."
    # Some providers repeat or revise the explicit field after their explanation.
    # The last field is the model's final answer, including a changed decision.
    # Do not ask another model to adjudicate, or merge contradictory fields.
    if not matches:
        raise ValueError("Reader must emit a nonempty final Answer: line")
    value = matches[-1].group(1).strip()
    if not value:
        # "Answer:" alone on its line, with the value on the next nonempty line, unless that line
        # opens another field (an empty answer followed by "Explanation: ..." stays an error).
        value = next((line.strip() for line in raw[matches[-1].end():].splitlines() if line.strip()), "")
        if re.match(r"\**\s*(?:explanation|evidence|reasoning)\s*\**\s*:", value, re.IGNORECASE):
            value = ""
    if not value:
        raise ValueError("Reader must emit a nonempty final Answer: line")
    return value


def parse_console_reply(raw, presented_ids):
    """Accept reported IDs only, never infer usage from answer text or retrieval scores.

    A missing/malformed usage list leaves all cards unmarked. Recover a complete answer string
    from damaged JSON when possible; protocol fragments must never enter assistant history.
    """
    value = raw.strip()
    if value.startswith("```"):
        value = re.sub(r"^```(?:json)?\s*", "", value, flags=re.IGNORECASE)
        value = re.sub(r"\s*```$", "", value)
    if not value:
        raise ValueError("Reader returned an empty reply")
    embedded = re.search(r'\{\s*"answer"\s*:', value)
    if embedded and not value.startswith(("{", "[")):
        value = value[embedded.start():]           # prose followed by the report: the report holds the answer
    if value.startswith("["):
        try:
            listed = json.loads(value, strict=False)
        except ValueError:
            if not re.search(r'"answer"\s*:', value):
                if re.match(r'\[\s*[\[{"]', value):
                    raise ValueError("Reader returned malformed JSON without a complete answer") from None
                return value, []            # prose that opens with a bracket, e.g. an image reference
            if "{" not in value:
                raise ValueError("Reader returned malformed JSON without a complete answer") from None
            value = value[value.index("{"):]       # a report wrapped in a list, possibly cut off
        else:
            if not (isinstance(listed, list) and listed and isinstance(listed[0], dict)):
                raise ValueError("Reader returned a JSON list instead of an answer")
            value = json.dumps(listed[0])
    if not value.startswith("{"):
        return value, []                    # legacy plain reply: no evidence attribution
    report = None
    with contextlib.suppress(ValueError):
        report = json.JSONDecoder(strict=False).raw_decode(value)[0]   # text after the object is ignored
    report = report if isinstance(report, dict) else {}
    answer = report.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        match = re.search(r'"answer"\s*:\s*("(?:\\.|[^"\\])*")', value)
        if not match:
            raise ValueError("Reader must return a nonempty answer string")
        answer = json.loads(match.group(1), strict=False)
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("Reader must return a nonempty answer string")
    claimed = report.get("used_factual_ids", [])
    used = {bid for bid in claimed if isinstance(bid, str)} if isinstance(claimed, list) else set()
    return answer.strip(), [bid for bid in presented_ids if bid in used]


def cited_image_ids(answer, image_ids):
    """The image IDs an answer names, in order of first mention, among the images the Reader was shown.

    An ID counts written in full (D11:IMG_007) or, when the Reader drops the session part, by a suffix that
    only one shown image has (IMG_007). IDs the Reader was not shown are never matched.
    """
    tails = {}
    for iid in image_ids:
        if ":" in iid:
            tails.setdefault(iid.rsplit(":", 1)[1].casefold(), []).append(iid)
    first = {}
    for iid in image_ids:
        forms = [iid]
        tail = iid.rsplit(":", 1)[1] if ":" in iid else None
        if tail and len(tails[tail.casefold()]) == 1:
            forms.append(tail)
        for form in forms:
            match = re.search(rf"(?<![\w:]){re.escape(form)}(?!\w)", answer, flags=re.IGNORECASE)
            if match and match.start() < first.get(iid, len(answer) + 1):
                first[iid] = match.start()
    return sorted(first, key=first.get)


def expand_image_ids(answer, image_ids):
    """Write image IDs the answer shortened (IMG_007 for D11:IMG_007) in the full form the Reader was shown.

    Only a suffix that exactly one shown image has is expanded, and only where it is not already
    part of a longer ID. Returns the answer unchanged when nothing qualifies.
    """
    tails = {}
    for iid in image_ids:
        if ":" in iid:
            tails.setdefault(iid.rsplit(":", 1)[1].casefold(), []).append(iid)
    unique = {tail: ids[0] for tail, ids in tails.items() if len(ids) == 1}
    if not unique:
        return answer
    pattern = r"(?<![\w:])(" + "|".join(re.escape(t) for t in sorted(unique, key=len, reverse=True)) + r")(?![\w:])"
    return re.sub(pattern, lambda m: unique[m.group(1).casefold()], answer, flags=re.IGNORECASE)


class AnswerPreview:
    """Emit the JSON answer field of a streamed console reader reply."""

    def __init__(self, on_delta):
        self.on_delta = on_delta
        self.raw = ""
        self.emitted = ""
        self.start = None

    def feed(self, chunk):
        self.raw += chunk
        if self.start is None:
            match = re.search(r'"answer"\s*:\s*"', self.raw)
            if not match:
                return
            self.start = match.end()
        escaped = False
        end = None
        for index in range(self.start, len(self.raw)):
            char = self.raw[index]
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                end = index
                break
        fragment = self.raw[self.start:end] if end is not None else self.raw[self.start:]
        try:
            text = json.loads('"' + fragment + '"')
        except ValueError:
            return
        if len(text) > len(self.emitted):
            delta = text[len(self.emitted):]
            self.emitted = text
            self.on_delta(delta)
