"""Grounded schedule conflicts and explicit, replay-safe user decisions."""
import hashlib
import json
from . import schedules

MAX_PENDING = 8
MAX_ARCHIVE = 32


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:20]


def snapshot(item):
    return {key: item.get(key) for key in ('id', 'title', 'date', 'responsibility', 'needsReplan', 'manual_revision')}


def _text(value, limit):
    return value.strip() if isinstance(value, str) and 0 < len(value.strip()) <= limit else None


def proposals(response, payload, timestamp):
    rows = response.get('schedule_updates', [])
    turns = payload.get('original_turns', [])
    current = turns[-1] if turns else None
    if not current or not str(current.get('id', '')).startswith('chat_') or not isinstance(rows, list):
        return []
    existing = {s['id']: s for s in payload.get('existing_schedules', []) if s.get('status') == 'open'}
    result = []
    for raw in rows[:MAX_PENDING]:
        if not isinstance(raw, dict):
            continue
        quote = _text(raw.get('quote'), 240)
        title, message = _text(raw.get('title'), 100), _text(raw.get('message'), 500)
        prompt = _text(raw.get('replan_prompt'), 100)
        todo_title = _text(raw.get('replan_title'), 80)
        ids = raw.get('affected_ids')
        if (raw.get('turn_id') != current['id'] or not quote or quote not in current.get('user', '')
                or not title or not message or not prompt or len(prompt.split()) > 18 or not todo_title
                or not isinstance(ids, list) or not ids or any(not isinstance(i, str) or i not in existing for i in ids)):
            continue
        ids = sorted(set(ids))
        anchor = raw.get('anchor_id')
        if anchor not in ids or not schedules._date(existing[anchor].get('date')):
            anchor = None
        cause = _hash([current['id'], ids, quote])
        snapshots = [snapshot(existing[i]) for i in ids]
        item = {'id': 'schedule_conflict_' + _hash([cause, snapshots]), 'cause_key': cause,
                'title': title, 'message': message, 'affectedIds': ids, 'status': 'pending',
                'source_turn_id': current['id'], 'source_quote': quote,
                'session_id': current.get('session_id'), 'snapshots': snapshots,
                'replan_prompt': prompt, 'replan_title': todo_title,
                'createdAt': timestamp, 'updatedAt': timestamp,
                'options': [{'id': 'replan', 'action': 'replan', 'label': 'Keep dates and replan responsibilities'}]}
        if anchor:
            item['anchorId'] = anchor
            item['anchorDate'] = existing[anchor]['date']
            item['anchorTitle'] = existing[anchor]['title']
            item['options'].append({'id': 'reschedule', 'action': 'reschedule', 'label': 'Choose a new date', 'requiresDate': True})
        if not any(old['cause_key'] == cause for old in result):
            result.append(item)
    return result


def _matches(item, existing):
    for old in item.get('snapshots', []):
        current = existing.get(old['id'])
        if current is None:
            return False
        # Completing a task must never reopen or move it, but does not block the remaining tasks.
        if current.get('status') != 'done' and snapshot(current) != old:
            return False
    return True


def merge(pending, incoming, archive, items):
    existing = {s['id']: s for s in items}
    handled = {s.get('cause_key') for s in archive}
    result = []
    for item in pending + incoming:
        if item.get('cause_key') in handled or not _matches(item, existing):
            continue
        if not any(existing.get(i, {}).get('status') == 'open' for i in item['affectedIds']):
            continue
        if not any(old['cause_key'] == item['cause_key'] for old in result):
            result.append(item)
    return result[-MAX_PENDING:]


def public(items, session_id=None):
    keys = ('id', 'title', 'message', 'affectedIds', 'status', 'options', 'anchorId', 'anchorDate', 'anchorTitle', 'createdAt', 'updatedAt', 'session_id')
    return [{key: item[key] for key in keys if key in item} for item in items
            if item.get('status') == 'pending' and (session_id is None or item.get('session_id') == session_id)]


def resolve(state, update_id, option_id, date, timestamp):
    """Mutate a locked insights state; never call a model, graph writer, or external service."""
    pending = state.get('schedule_updates', [])
    archive = state.setdefault('schedule_archive', [])
    old = next((item for item in archive if item['id'] == update_id), None)
    decision = {'option_id': option_id, 'date': date if option_id == 'reschedule' else None}
    if old:
        if old.get('resolution', {}).get('choice') == decision:
            return False
        raise ValueError('This schedule update has already been resolved. Refresh before choosing again.')
    update = next((item for item in pending if item['id'] == update_id), None)
    if not update:
        raise ValueError('This schedule update is no longer available. Refresh and review the current plan.')
    items = state.get('schedules', [])
    existing = {item['id']: item for item in items}
    if not _matches(update, existing):
        raise ValueError('The affected schedule changed. Refresh and review it before applying this choice.')
    if option_id != 'dismiss' and not any(o['id'] == option_id for o in update['options']):
        raise ValueError('Choose one of the available schedule options.')
    delta = None
    if option_id == 'reschedule':
        if existing.get(update.get('anchorId'), {}).get('status') != 'open':
            raise ValueError('The reference task is already complete. Refresh before rescheduling.')
        target = schedules._date(date)
        anchor = schedules._date(update.get('anchorDate'))
        if not target or not anchor:
            raise ValueError('Choose a valid date in YYYY-MM-DD format.')
        delta = target - anchor
    opened = [existing[i] for i in update['affectedIds'] if existing[i].get('status') == 'open']
    # Validate every resulting date before touching any task.
    shifted = {}
    if delta is not None:
        try:
            shifted = {s['id']: (schedules._date(s['date']) + delta).isoformat() for s in opened if s.get('date')}
        except (TypeError, ValueError, OverflowError):
            raise ValueError('The new date would move a task outside the supported date range.') from None
    revision = state.get('action_revision', 0) + 1
    if option_id != 'dismiss':
        for item in opened:
            if item['id'] in shifted:
                item['date'] = shifted[item['id']]
            item.update(needsReplan=True, replan_after_turn=update['source_turn_id'],
                        manual_revision=revision, updatedAt=timestamp)
            if option_id == 'replan':
                item.pop('responsibility', None)
        if opened:
            action_key = 'replan-schedule-' + _hash(sorted(s['id'] for s in opened))
            todo_id = 'todo_' + _hash(action_key)
            # The confirmed choice is included in the next conversation request.
            details = 'Keep the current dates and review responsibilities.' if option_id == 'replan' else f'Use {date} for {update["anchorTitle"]}; the related dates have shifted.'
            todo = {'id': todo_id, 'action_key': action_key, 'title': update['replan_title'],
                    'prompt': update['replan_prompt'], 'reason': details, 'kind': 'next_step',
                    'status': 'open', 'rank': 1, 'updatedAt': timestamp, 'manual_revision': revision,
                    'replan_schedule_ids': [s['id'] for s in opened]}
            # Prompt carries decision context as a concise request, without relying on cross-session cache.
            tasks_text = '; '.join(s['title'] + (f" ({s['date']})" if s.get('date') else ' (no date)')
                                   + (f" — {s['responsibility']}" if s.get('responsibility') else '') for s in opened)
            todo['prompt'] = f"{update['source_quote']} {update['replan_prompt']} {details} Current commitments: {tasks_text}."
            existing_todos = [t for t in state.get('todos', []) if t.get('action_key') != action_key]
            state['todos'] = [todo] + existing_todos[:4]
            for rank, item in enumerate(state['todos'], 1):
                item['rank'] = rank
    update = {**update, 'status': 'dismissed' if option_id == 'dismiss' else 'applied', 'updatedAt': timestamp,
              'resolution': {'choice': decision, 'at': timestamp}}
    archive.append(update)
    state['schedule_archive'] = archive[-MAX_ARCHIVE:]
    state['schedule_updates'] = [s for s in pending if s['id'] != update_id]
    state['schedules'] = schedules.ordered(items)
    state.update(action_revision=revision, updatedAt=timestamp)
    return True
