"""Hash-chained envelopes for revision-memory replay and audit."""

from datetime import datetime, timezone
import time
import uuid

from .event_ledger import canonical, digest


SOURCE_CONFIDENCE = {
    'system': 1.0,
    'user_confirmation': 1.0,
    'user_statement': 1.0,
    'user_undo': 1.0,
    'tool_receipt': .9,
    'document': .7,
    'web': .5,
    'model_inference': .2,
}


def source_confidence(source):
    if source not in SOURCE_CONFIDENCE:
        raise ValueError('Unsupported revision ledger source')
    return SOURCE_CONFIDENCE[source]


def make_ledger_event(kind, payload, *, source, idempotency_key, parent_event_id,
                      parent_hash, state_version, confidence=None, event_id=None,
                      monotonic_ns=None, wall_ns=None):
    if not isinstance(kind, str) or not kind:
        raise ValueError('Ledger event kind is required')
    if not isinstance(payload, dict):
        raise ValueError('Ledger event payload must be an object')
    if not isinstance(idempotency_key, str) or not idempotency_key:
        raise ValueError('Ledger idempotency key is required')
    if not isinstance(state_version, int) or state_version < 0:
        raise ValueError('Ledger state version must be nonnegative')
    event_id = event_id or uuid.uuid4().hex
    if not isinstance(event_id, str) or not event_id:
        raise ValueError('Ledger event id is required')
    if parent_event_id is not None and not isinstance(parent_event_id, str):
        raise ValueError('Invalid parent event id')
    if not isinstance(parent_hash, str):
        raise ValueError('Invalid parent event hash')
    mono = time.perf_counter_ns() if monotonic_ns is None else monotonic_ns
    wall = time.time_ns() if wall_ns is None else wall_ns
    if not isinstance(mono, int) or not isinstance(wall, int):
        raise ValueError('Ledger timestamps must be integers')
    confidence = (
        source_confidence(source)
        if confidence is None
        else confidence
    )
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise ValueError('Ledger confidence must be numeric')
    if not 0 <= confidence <= 1:
        raise ValueError('Ledger confidence must be between zero and one')

    event = {
        'event_id': event_id,
        'parent_event_id': parent_event_id,
        'parent_hash': parent_hash,
        'kind': kind,
        'monotonic_ns': mono,
        'wall_ns': wall,
        'recorded_at_utc': datetime.fromtimestamp(
            wall / 1_000_000_000,
            tz=timezone.utc,
        ).isoformat(),
        'source': source,
        'confidence': float(confidence),
        'state_version': state_version,
        'idempotency_key': idempotency_key,
        'payload': payload,
    }
    event['payload_sha256'] = digest(canonical(payload).encode('utf-8'))
    event['event_hash'] = digest((parent_hash + canonical(event)).encode('utf-8'))
    return event


def verify_ledger_events(events):
    parent_event_id = None
    parent_hash = ''
    for expected_sequence, event in enumerate(events, 1):
        if event.get('state_version') != expected_sequence - 1:
            raise ValueError(f'Ledger state version mismatch at event {expected_sequence}')
        if event.get('parent_event_id') != parent_event_id:
            raise ValueError(f'Ledger parent event mismatch at event {expected_sequence}')
        if event.get('parent_hash') != parent_hash:
            raise ValueError(f'Ledger parent hash mismatch at event {expected_sequence}')
        base = {
            key: value
            for key, value in event.items()
            if key != 'event_hash'
        }
        payload_hash = digest(canonical(base['payload']).encode('utf-8'))
        if event.get('payload_sha256') != payload_hash:
            raise ValueError(f'Ledger payload hash mismatch at event {expected_sequence}')
        expected_hash = digest(
            (parent_hash + canonical(base)).encode('utf-8')
        )
        if event.get('event_hash') != expected_hash:
            raise ValueError(f'Ledger event hash mismatch at event {expected_sequence}')
        parent_event_id = event['event_id']
        parent_hash = expected_hash
    return {
        'events': len(events),
        'head_hash': parent_hash,
        'head_event_id': parent_event_id,
    }
