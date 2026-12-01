"""Validated user commitments, merged independently of optional chat suggestions."""
import calendar
import datetime as dt
import hashlib
import re
import unicodedata

MAX_OPEN = 8
MAX_DONE = 20


def _normal(value):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", value).casefold()))


def _date(value):
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        return None
    try:
        return dt.date.fromisoformat(value)
    except ValueError:
        return None


def _grounded_date(value, date_text, source):
    """Keep only an exact or unambiguously resolvable date from the user's own words."""
    day = _date(value)
    if (not day or not isinstance(date_text, str) or not date_text.strip() or len(date_text) > 160
            or date_text not in source["user"]):
        return None
    phrase = date_text.strip().casefold()
    source_day = _date(str(source.get("date") or "")[:10])
    resolved = _date(phrase)
    if resolved is None:
        numeric = re.fullmatch(r"(\d{4})[年/.-](\d{1,2})[月/.-](\d{1,2})日?", phrase)
        if numeric:
            try:
                resolved = dt.date(*map(int, numeric.groups()))
            except ValueError:
                return None
    if resolved is None:
        # Full named dates have no locale-dependent month/day ambiguity.
        for pattern in ("%B %d, %Y", "%B %d %Y", "%d %B %Y", "%b %d, %Y", "%b %d %Y", "%d %b %Y"):
            try:
                resolved = dt.datetime.strptime(phrase, pattern).date()
                break
            except ValueError:
                pass
    if resolved is None and source_day:
        offsets = {"today": 0, "tomorrow": 1, "the day after tomorrow": 2,
                   "今天": 0, "明天": 1, "后天": 2}
        if phrase in offsets:
            resolved = source_day + dt.timedelta(days=offsets[phrase])
        else:
            relative = re.fullmatch(r"(?:in (\d+) days?|(\d+)天后)", phrase)
            if relative:
                try:
                    resolved = source_day + dt.timedelta(days=int(next(g for g in relative.groups() if g)))
                except (OverflowError, ValueError):
                    return None
            else:
                weekday = re.fullmatch(r"(?:this |on )?(monday|tuesday|wednesday|thursday|friday|saturday|sunday)", phrase)
                if weekday:
                    offset = (list(calendar.day_name).index(weekday[1].title()) - source_day.weekday()) % 7
                    resolved = source_day + dt.timedelta(days=offset)
    if resolved != day or (source_day and day < source_day):
        return None
    return day.isoformat()


def proposals(response, payload, generated_at):
    """Malformed or unsupported dates become undated; unsupported commitments are dropped."""
    rows = response.get("schedules", [])
    if not isinstance(rows, list):
        return []
    sources = {turn["id"]: turn for turn in payload.get("original_turns", [])}
    existing = {_normal(s.get("action_key", "")): s for s in payload.get("existing_schedules", [])}
    latest_id = next(reversed(sources), None)
    result = []
    for raw in rows[:24]:
        if not isinstance(raw, dict):
            continue
        title, key, quote = raw.get("title"), raw.get("action_key"), raw.get("quote")
        source_id = raw.get("turn_id")
        source = sources.get(source_id) if isinstance(source_id, str) else None
        if (not isinstance(title, str) or not 1 <= len(title.strip()) <= 120
                or not isinstance(key, str) or not 1 <= len(key.strip()) <= 160
                or not isinstance(quote, str) or not quote.strip() or len(quote) > 1600
                or not source or quote not in source.get("user", "")):
            continue
        key = _normal(key)
        if not key:
            continue
        prior = existing.get(key)
        plan_quote = raw.get("plan_quote")
        replanned = bool(raw.get("replanned") is True and prior and prior.get("needsReplan")
                         and source_id == latest_id and source_id != prior.get("replan_after_turn")
                         and isinstance(plan_quote, str) and plan_quote.strip()
                         and len(plan_quote) <= 1600 and plan_quote in source.get("assistant", ""))
        date_source_id = raw.get("date_turn_id") or source_id
        date_source = sources.get(date_source_id) if isinstance(date_source_id, str) else None
        day = _grounded_date(raw.get("date"), raw.get("date_text"), date_source) if date_source else None
        item = {"id": "schedule_" + hashlib.sha256(key.encode()).hexdigest()[:20],
                "action_key": key, "title": title.strip(), "date": day,
                "date_cleared": (raw.get("date_cleared") is True and raw.get("date") is None
                                 and raw.get("date_text") is None),
                "status": "open", "updatedAt": generated_at,
                "source_turn_id": raw["turn_id"], "source_quote": quote,
                "source_ordinal": max((s["ordinal"] for s in (source, date_source if day else None)
                                       if s and isinstance(s.get("ordinal"), (int, float))), default=None)}
        responsibility = raw.get("responsibility")
        if (isinstance(responsibility, str) and 0 < len(responsibility.strip()) <= 120
                and (responsibility.strip().casefold() in source.get("user", "").casefold()
                     or (replanned and responsibility.strip().casefold() in plan_quote.casefold()))):
            item["responsibility"] = responsibility.strip()
        if replanned:
            item["needsReplan"] = False
            item["plan_quote"] = plan_quote
        previous = next((t for t in result if same(item, t)), None)
        if previous is None:
            result.append(item)
        elif ((item["source_ordinal"] if item["source_ordinal"] is not None else list(sources).index(raw["turn_id"]))
              >= (previous["source_ordinal"] if previous["source_ordinal"] is not None else list(sources).index(previous["source_turn_id"]))):
            day = None if item["date_cleared"] else item["date"] or previous["date"]
            previous.update({**item, "date": day})
    return result


def same(left, right):
    return (left.get("action_key") == right.get("action_key")
            or _normal(left.get("title", "")) == _normal(right.get("title", "")))


def ordered(items):
    opened = sorted((t for t in items if t.get("status") == "open"),
                    key=lambda t: (t.get("date") is None, t.get("date") or "", t.get("id", "")))
    done = sorted((t for t in items if t.get("status") == "done"),
                  key=lambda t: (t.get("completedAt", ""), t.get("id", "")), reverse=True)
    return opened[:MAX_OPEN] + done[:MAX_DONE]


def merge(existing, incoming, action_revision):
    """Keep commitments across context windows and preserve later manual state changes."""
    result = [dict(item) for item in existing]
    for item in incoming:
        prior = next((t for t in result if same(item, t)), None)
        if prior:
            if prior.get("status") == "done" or prior.get("manual_revision", 0) > action_revision:
                continue
            # An older remembered commitment must not overwrite a later reschedule.
            if (isinstance(item.get("source_ordinal"), (int, float))
                    and isinstance(prior.get("source_ordinal"), (int, float))
                    and item["source_ordinal"] < prior["source_ordinal"]):
                continue
            day = None if item.get("date_cleared") else item.get("date") or prior.get("date")
            prior.update({**item, "id": prior["id"], "action_key": prior["action_key"], "date": day})
        elif sum(t.get("status") == "open" for t in result) < MAX_OPEN:
            result.append(dict(item))
    return ordered(result)


def public(items):
    keys = ("id", "title", "date", "status", "updatedAt", "completedAt", "responsibility", "needsReplan")
    return [{k: item[k] for k in keys if k in item} for item in ordered(items)]
