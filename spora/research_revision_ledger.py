"""Hash-chained envelopes for revision-memory replay and audit."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
import uuid

from .event_ledger import canonical, digest


SOURCE_CONFIDENCE = {
    'system': 1.0,
    'user_confirmation': 1.0,
    'user_statement': 1.0,
    'user_undo': 1.0,
    'verified_tool': 1.0,
    'tool_receipt': .9,
    'document': .7,
    'web': .5,
    'model_inference': .2,
}
SEGMENT_FORMAT = 'spora-revision-ledger-segment-v1'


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


def verify_ledger_events(events, *, initial_parent_event_id=None,
                         initial_parent_hash='', start_version=0):
    if not isinstance(start_version, int) or start_version < 0:
        raise ValueError('Ledger start version must be nonnegative')
    if not isinstance(initial_parent_hash, str):
        raise ValueError('Ledger initial parent hash must be a string')
    parent_event_id = initial_parent_event_id
    parent_hash = initial_parent_hash
    expected_version = start_version
    for event in events:
        if event.get('state_version') != expected_version:
            raise ValueError(
                f'Ledger state version mismatch at event {expected_version}'
            )
        if event.get('parent_event_id') != parent_event_id:
            raise ValueError(f'Ledger parent event mismatch at event {expected_version}')
        if event.get('parent_hash') != parent_hash:
            raise ValueError(f'Ledger parent hash mismatch at event {expected_version}')
        base = {
            key: value
            for key, value in event.items()
            if key != 'event_hash'
        }
        payload_hash = digest(canonical(base['payload']).encode('utf-8'))
        if event.get('payload_sha256') != payload_hash:
            raise ValueError(f'Ledger payload hash mismatch at event {expected_version}')
        expected_hash = digest(
            (parent_hash + canonical(base)).encode('utf-8')
        )
        if event.get('event_hash') != expected_hash:
            raise ValueError(f'Ledger event hash mismatch at event {expected_version}')
        parent_event_id = event['event_id']
        parent_hash = expected_hash
        expected_version += 1
    return {
        'events': len(events),
        'next_version': expected_version,
        'head_hash': parent_hash,
        'head_event_id': parent_event_id,
    }


def write_ledger_segment(root, events, *, initial_parent_event_id=None,
                         initial_parent_hash='', start_version=0):
    events = tuple(events)
    if not events:
        raise ValueError('Cannot write an empty ledger segment')
    summary = verify_ledger_events(
        events,
        initial_parent_event_id=initial_parent_event_id,
        initial_parent_hash=initial_parent_hash,
        start_version=start_version,
    )
    body = {
        'format': SEGMENT_FORMAT,
        'initial_parent_event_id': initial_parent_event_id,
        'initial_parent_hash': initial_parent_hash,
        'start_version': start_version,
        'events': list(events),
    }
    encoded = canonical(body).encode('utf-8')
    segment_sha256 = digest(encoded)
    root = Path(root)
    directory = root / 'ledger-segments'
    directory.mkdir(parents=True, exist_ok=True)
    filename = (
        f'segment-{start_version:08d}-{summary["next_version"] - 1:08d}-'
        f'{summary["head_hash"][:16]}.json'
    )
    path = directory / filename
    payload = {**body, 'segment_sha256': segment_sha256}
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', encoding='utf-8', newline='\n') as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    return {
        'format': SEGMENT_FORMAT,
        'path': path.relative_to(root).as_posix(),
        'start_version': start_version,
        'end_version': summary['next_version'] - 1,
        'count': len(events),
        'first_event_id': events[0]['event_id'],
        'last_event_id': events[-1]['event_id'],
        'initial_parent_event_id': initial_parent_event_id,
        'initial_parent_hash': initial_parent_hash,
        'head_hash': summary['head_hash'],
        'segment_sha256': segment_sha256,
    }


def read_ledger_segment(root, manifest):
    root = Path(root).resolve()
    path = (root / manifest['path']).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError('Ledger segment path is missing or outside the profile')
    try:
        payload = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError('Ledger segment is unreadable') from error
    if not isinstance(payload, dict) or payload.get('format') != SEGMENT_FORMAT:
        raise ValueError('Ledger segment format is invalid')
    events = payload.get('events')
    if not isinstance(events, list):
        raise ValueError('Ledger segment events are invalid')
    body = {
        'format': payload['format'],
        'initial_parent_event_id': payload.get('initial_parent_event_id'),
        'initial_parent_hash': payload.get('initial_parent_hash', ''),
        'start_version': payload.get('start_version'),
        'events': events,
    }
    if digest(canonical(body).encode('utf-8')) != payload.get('segment_sha256'):
        raise ValueError('Ledger segment checksum mismatch')
    if manifest.get('segment_sha256') != payload.get('segment_sha256'):
        raise ValueError('Ledger segment manifest checksum mismatch')
    summary = verify_ledger_events(
        events,
        initial_parent_event_id=body['initial_parent_event_id'],
        initial_parent_hash=body['initial_parent_hash'],
        start_version=body['start_version'],
    )
    if (
        summary['next_version'] - 1 != manifest.get('end_version')
        or summary['head_hash'] != manifest.get('head_hash')
        or len(events) != manifest.get('count')
        or events[0]['event_id'] != manifest.get('first_event_id')
        or events[-1]['event_id'] != manifest.get('last_event_id')
    ):
        raise ValueError('Ledger segment manifest does not match its contents')
    return events


def verify_ledger_segments(segments, root):
    expected_parent_event_id = None
    expected_parent_hash = ''
    expected_version = 0
    events = []
    for index, manifest in enumerate(segments):
        if (
            manifest.get('initial_parent_event_id') != expected_parent_event_id
            or manifest.get('initial_parent_hash') != expected_parent_hash
            or manifest.get('start_version') != expected_version
        ):
            raise ValueError(f'Ledger segment chain mismatch at segment {index}')
        segment_events = read_ledger_segment(root, manifest)
        events.extend(segment_events)
        expected_parent_event_id = segment_events[-1]['event_id']
        expected_parent_hash = segment_events[-1]['event_hash']
        expected_version = manifest['end_version'] + 1
    return {
        'events': events,
        'next_version': expected_version,
        'head_hash': expected_parent_hash,
        'head_event_id': expected_parent_event_id,
    }
