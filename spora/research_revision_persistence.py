"""Lightweight persistence for bounded revision state files."""

import json
import os
from pathlib import Path

from .research_revision_state import RevisionState


FORMAT = 'spora-learned-revision-state-v1'


def load_revision_state(path, expected_head_sha256):
    path = Path(path)
    payload = json.loads(path.read_text(encoding='utf-8'))
    if (payload.get('format') != FORMAT
            or payload.get('head_sha256') != expected_head_sha256):
        raise ValueError('Persisted revision state belongs to a different learned head')
    revision = payload.get('revision', 0)
    if type(revision) is not int or revision < 0:
        raise ValueError('Invalid persisted revision number')
    values = payload.get('state')
    if not isinstance(values, dict):
        raise ValueError('Invalid persisted revision state')
    state = RevisionState()
    state.roles = dict(values.get('roles', {}))
    state.holders = dict(values.get('holders', {}))
    state.lenders = dict(values.get('lenders', {}))
    state.names = set(values.get('names', ()))
    legacy_focus = values.get('focus')
    state.role_focus = values.get('role_focus', legacy_focus)
    state.holder_focus = values.get('holder_focus', legacy_focus)
    state.history = list(values.get('history', ()))
    state.events = [dict(event) for event in values.get('events', ()) if isinstance(event, dict)]
    state.sources = dict(values.get('sources', {}))
    state.timestamps = dict(values.get('timestamps', {}))
    state.conflicts = {
        key: dict(value) for key, value in values.get('conflicts', {}).items()
    }
    state.pending = [dict(value) for value in values.get('pending', ())]
    state.decisions = [dict(value) for value in values.get('decisions', ())]
    state.time_value = values.get('time_value')
    state.time_history = list(values.get('time_history', ()))
    state.constraint_active = dict(values.get('constraint_active', {}))
    state.constraint_revoked = {
        family: list(items)
        for family, items in values.get('constraint_revoked', {}).items()
    }
    lifecycle = values.get('constraint_lifecycle')
    if lifecycle:
        state.constraint_lifecycle.restore(lifecycle)
    state.facts = dict(values.get('facts', {}))
    state.fact_records = {
        fact: [dict(record) for record in records]
        for fact, records in values.get('fact_records', {}).items()
    }
    state.fact_conflicts = {
        fact: dict(conflict)
        for fact, conflict in values.get('fact_conflicts', {}).items()
    }
    state.ledger_events = [
        dict(event) for event in values.get('ledger_events', ())
    ]
    state.ledger_head_hash = values.get('ledger_head_hash', '')
    state.ledger_event_count = values.get(
        'ledger_event_count',
        len(state.ledger_events),
    )
    state.ledger_base_event_id = values.get('ledger_base_event_id')
    state.ledger_base_hash = values.get('ledger_base_hash', '')
    state.ledger_segments = [
        dict(segment) for segment in values.get('ledger_segments', ())
    ]
    if (
        not state.ledger_events
        and not state.ledger_segments
        and not state.ledger_head_hash
    ):
        state.ledger_event_count = 0
        state.ledger_base_event_id = None
        state.ledger_base_hash = ''
    state.ledger_root = str(path.resolve().parent)
    state.rebuild_legacy_ledger()
    state.verify_event_ledger()
    state.session_id = values.get('session_id', 'local')
    if state.events and (
            not state.sources or not state.timestamps
            or set(state.sources) != set(state.timestamps)):
        state.rebuild_provenance()
    return state, revision


def save_revision_state(path, state, expected_head_sha256, revision, *,
                        ledger_segment_threshold=2048, ledger_keep_events=512):
    if type(revision) is not int or revision < 0:
        raise ValueError('Invalid persisted revision number')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state.ledger_root = str(path.resolve().parent)
    state.compact_ledger(
        path.resolve().parent,
        max_active_events=ledger_segment_threshold,
        keep_events=ledger_keep_events,
    )
    state.verify_event_ledger()
    next_revision = revision + 1
    payload = {
        'format': FORMAT,
        'revision': next_revision,
        'head_sha256': expected_head_sha256,
        'state': {
            'roles': state.roles,
            'holders': state.holders,
            'lenders': state.lenders,
            'names': sorted(state.names),
            'focus': state.role_focus,
            'role_focus': state.role_focus,
            'holder_focus': state.holder_focus,
            'history': state.history,
            'events': state.events,
            'sources': state.sources,
            'timestamps': state.timestamps,
            'conflicts': state.conflicts,
            'pending': state.pending,
            'decisions': state.decisions,
            'time_value': state.time_value,
            'time_history': list(state.time_history),
            'constraint_active': state.constraint_active,
            'constraint_revoked': state.constraint_revoked,
            'constraint_lifecycle': state.constraint_lifecycle.snapshot(),
            'facts': state.facts,
            'fact_records': state.fact_records,
            'fact_conflicts': state.fact_conflicts,
            'ledger_events': state.ledger_events,
            'ledger_head_hash': state.ledger_head_hash,
            'ledger_event_count': state.ledger_event_count,
            'ledger_base_event_id': state.ledger_base_event_id,
            'ledger_base_hash': state.ledger_base_hash,
            'ledger_segments': state.ledger_segments,
            'session_id': state.session_id,
        },
    }
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    os.replace(temporary, path)
    return next_revision
