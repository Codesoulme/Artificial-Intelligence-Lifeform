"""Read-only integration audit for SPORA growth records.

The audit normalizes existing ledgers into one deterministic report without
changing any runtime store. The report is a verification artifact, not a new
source of memory or feedback.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path

from .event_ledger import canonical, digest
from .research_revision_ledger import (
    verify_ledger_events,
    verify_ledger_segments,
)
from .structural_journal import audit_journal


FORMAT = 'spora-growth-audit-v1'
SUPPORTED_KINDS = {
    'revision_ledger',
    'structural_journal',
    'value_experience',
}
SOURCE_ORDER = {
    'revision_ledger': 0,
    'structural_journal': 1,
    'value_experience': 2,
}
_MANIFEST_FIELDS = {
    'format',
    'created_at_utc',
    'ordering',
    'sources',
    'events',
    'summary',
    'head_hash',
    'sha256',
}


@dataclass(frozen=True)
class GrowthSource:
    """A source file and its optional structural checkpoint dependency."""

    name: str
    kind: str
    path: Path
    checkpoint: Path | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError('Growth source name is required')
        if self.kind not in SUPPORTED_KINDS:
            raise ValueError(f'Unsupported growth source kind: {self.kind}')
        object.__setattr__(self, 'path', Path(self.path).resolve())
        if self.checkpoint is not None:
            object.__setattr__(self, 'checkpoint', Path(self.checkpoint).resolve())


def _sha256_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def _stable_bytes(path):
    path = Path(path).resolve()
    if not path.is_file():
        raise ValueError(f'Growth source file is missing: {path}')
    first = path.read_bytes()
    second = path.read_bytes()
    if first != second:
        raise ValueError(f'Growth source changed while being audited: {path}')
    return first, _sha256_bytes(first)


def _stable_file_sha256(path):
    path = Path(path).resolve()
    if not path.is_file():
        raise ValueError(f'Growth dependency file is missing: {path}')
    first = _sha256_bytes(path.read_bytes())
    second = _sha256_bytes(path.read_bytes())
    if first != second:
        raise ValueError(f'Growth dependency changed while being audited: {path}')
    return first


def _json_object(raw, description):
    try:
        value = json.loads(raw.decode('utf-8'))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f'{description} contains invalid JSON') from error
    if not isinstance(value, dict):
        raise ValueError(f'{description} must be a JSON object')
    return value


def _finite_number(value, description):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{description} must be numeric')
    if not math.isfinite(float(value)):
        raise ValueError(f'{description} must be finite')
    return float(value)


def _payload_summary(payload):
    if not isinstance(payload, dict):
        raise ValueError('Growth event payload must be an object')
    encoded = canonical(payload).encode('utf-8')
    return {'keys': sorted(str(key) for key in payload), 'bytes': len(encoded)}


def _source_event_id(event, fallback):
    for key in ('event_id', 'id'):
        if key not in event:
            continue
        value = event[key]
        if not isinstance(value, str) or not value:
            raise ValueError(f'Growth source {key} must be nonempty text')
        return value
    return fallback


def _make_normalized_event(
    source,
    source_sequence,
    source_event_id,
    kind,
    payload,
    *,
    source_label=None,
    confidence=None,
    state_version=None,
    idempotency_key=None,
    recorded_at_utc=None,
):
    if not isinstance(source_event_id, str) or not source_event_id:
        raise ValueError('Growth source event id is required')
    if not isinstance(kind, str) or not kind:
        raise ValueError('Growth event kind is required')
    if type(source_sequence) is not int or source_sequence < 1:
        raise ValueError('Growth source sequence must be positive')
    summary = _payload_summary(payload)
    payload_sha256 = _sha256_bytes(canonical(payload).encode('utf-8'))
    if confidence is not None:
        confidence = _finite_number(confidence, 'Growth event confidence')
        if not 0 <= confidence <= 1:
            raise ValueError('Growth event confidence must be between zero and one')
    if state_version is not None and (
        type(state_version) is not int or state_version < 0
    ):
        raise ValueError('Growth event state version must be nonnegative')
    if recorded_at_utc is not None and not isinstance(recorded_at_utc, str):
        raise ValueError('Growth event timestamp must be text')
    if idempotency_key is None:
        idempotency_key = f'{source.name}:{source_sequence}:{source_event_id}'
    if not isinstance(idempotency_key, str) or not idempotency_key:
        raise ValueError('Growth event idempotency key is required')
    source_label = source_label or source.kind
    if not isinstance(source_label, str) or not source_label:
        raise ValueError('Growth event source is required')
    event_id = digest(canonical({
        'source_name': source.name,
        'source_sequence': source_sequence,
        'source_event_id': source_event_id,
        'kind': kind,
        'payload_sha256': payload_sha256,
    }).encode('utf-8'))
    return {
        'event_id': event_id,
        'source_name': source.name,
        'source_kind': source.kind,
        'source_sequence': source_sequence,
        'source_event_id': source_event_id,
        'kind': kind,
        'source': source_label,
        'confidence': confidence,
        'state_version': state_version,
        'idempotency_key': idempotency_key,
        'recorded_at_utc': recorded_at_utc,
        'payload_sha256': payload_sha256,
        'payload_summary': summary,
    }


def _validate_unique_source_ids(events, source):
    event_ids = set()
    idempotency_keys = set()
    for event in events:
        source_event_id = event['source_event_id']
        if source_event_id in event_ids:
            raise ValueError(
                f'Duplicate event id in {source.kind} source {source.name}: '
                f'{source_event_id}'
            )
        event_ids.add(source_event_id)
        key = event['idempotency_key']
        if key in idempotency_keys:
            raise ValueError(
                f'Duplicate idempotency key in source {source.name}: {key}'
            )
        idempotency_keys.add(key)


def _revision_source(source):
    raw, source_sha256 = _stable_bytes(source.path)
    payload = _json_object(raw, 'Revision state')
    if payload.get('format') != 'spora-learned-revision-state-v1':
        raise ValueError('Unsupported persisted revision state format')
    values = payload.get('state')
    if not isinstance(values, dict):
        raise ValueError('Persisted revision state body is invalid')
    active = values.get('ledger_events', [])
    segments = values.get('ledger_segments', [])
    if not isinstance(active, list) or not isinstance(segments, list):
        raise ValueError('Persisted revision ledger containers are invalid')
    root = source.path.parent.resolve()
    segment_events = []
    dependencies = []
    if segments:
        verified_segments = verify_ledger_segments(segments, root)
        segment_events = list(verified_segments['events'])
        if (
            base_event_id := values.get('ledger_base_event_id')
        ) != segment_events[-1]['event_id'] or (
            base_hash := values.get('ledger_base_hash', '')
        ) != segment_events[-1]['event_hash']:
            raise ValueError('Persisted revision ledger segment base mismatch')
        for manifest in segments:
            segment_path = (root / manifest['path']).resolve()
            segment_sha256 = _stable_file_sha256(segment_path)
            dependencies.append({
                'path': str(segment_path),
                'sha256': segment_sha256,
                'bytes': segment_path.stat().st_size,
            })
    event_count = values.get(
        'ledger_event_count', len(segment_events) + len(active)
    )
    if type(event_count) is not int or event_count < 0:
        raise ValueError('Persisted revision ledger event count is invalid')
    if event_count != len(segment_events) + len(active):
        raise ValueError('Persisted revision ledger event count mismatch')
    base_event_id = values.get('ledger_base_event_id')
    base_hash = values.get('ledger_base_hash', '')
    if base_event_id is not None and not isinstance(base_event_id, str):
        raise ValueError('Persisted revision ledger base event id is invalid')
    if not isinstance(base_hash, str):
        raise ValueError('Persisted revision ledger base hash is invalid')
    start_version = event_count - len(active)
    if start_version < 0:
        raise ValueError('Persisted revision ledger start version is invalid')
    active_summary = verify_ledger_events(
        active,
        initial_parent_event_id=base_event_id,
        initial_parent_hash=base_hash,
        start_version=start_version,
    )
    expected_head = (
        active_summary['head_hash']
        if active
        else (segment_events[-1]['event_hash'] if segment_events else base_hash)
    )
    if values.get('ledger_head_hash', '') != expected_head:
        raise ValueError('Persisted revision ledger head mismatch')
    events = []
    seen_event_ids = set()
    seen_keys = set()
    for sequence, event in enumerate(segment_events + list(active), start=1):
        if not isinstance(event, dict):
            raise ValueError('Persisted revision ledger event is invalid')
        event_id = event.get('event_id')
        key = event.get('idempotency_key')
        if not isinstance(event_id, str) or not event_id or event_id in seen_event_ids:
            raise ValueError('Persisted revision ledger event id is missing or duplicated')
        if not isinstance(key, str) or not key or key in seen_keys:
            raise ValueError('Persisted revision ledger idempotency key is missing or duplicated')
        seen_event_ids.add(event_id)
        seen_keys.add(key)
        payload_value = event.get('payload')
        if not isinstance(payload_value, dict):
            raise ValueError('Persisted revision ledger payload is invalid')
        claimed_payload_sha256 = event.get('payload_sha256')
        actual_payload_sha256 = _sha256_bytes(
            canonical(payload_value).encode('utf-8')
        )
        if claimed_payload_sha256 != actual_payload_sha256:
            raise ValueError('Persisted revision ledger payload hash mismatch')
        events.append(_make_normalized_event(
            source,
            sequence,
            event_id,
            event.get('kind'),
            payload_value,
            source_label=event.get('source'),
            confidence=event.get('confidence'),
            state_version=event.get('state_version'),
            idempotency_key=key,
            recorded_at_utc=event.get('recorded_at_utc'),
        ))
    descriptor = {
        'name': source.name,
        'kind': source.kind,
        'path': str(source.path),
        'sha256': source_sha256,
        'bytes': len(raw),
        'event_count': len(events),
        'source_head_hash': values.get('ledger_head_hash', ''),
        'dependencies': dependencies,
    }
    if _stable_file_sha256(source.path) != source_sha256:
        raise ValueError(f'Revision state changed while being audited: {source.path}')
    return descriptor, events


def _structural_source(source):
    checkpoint = source.checkpoint
    if checkpoint is None:
        raise ValueError('Structural journal requires its checkpoint path')
    checkpoint_sha256 = _stable_file_sha256(checkpoint)
    raw, source_sha256 = _stable_bytes(source.path)
    report = audit_journal(source.path, checkpoint_sha256)
    if _stable_file_sha256(source.path) != source_sha256:
        raise ValueError(
            f'Structural journal changed while being audited: {source.path}'
        )
    events = []
    for sequence, row in enumerate(report['events'], start=1):
        event = row.get('event')
        if not isinstance(event, dict):
            raise ValueError('Structural journal event is invalid')
        confidence = event.get('quality')
        if confidence is not None and (
            isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
        ):
            confidence = None
        state_version = event.get('revision_after')
        if type(state_version) is not int or state_version < 0:
            state_version = None
        events.append(_make_normalized_event(
            source,
            sequence,
            row['sha256'],
            event.get('kind', 'finite_observation'),
            event,
            source_label=event.get('source') or 'structural_journal',
            confidence=confidence,
            state_version=state_version,
            idempotency_key=f'{source.name}:{sequence}:{row["sha256"]}',
            recorded_at_utc=event.get('recorded_at_utc'),
        ))
    _validate_unique_source_ids(events, source)
    descriptor = {
        'name': source.name,
        'kind': source.kind,
        'path': str(source.path),
        'sha256': source_sha256,
        'bytes': len(raw),
        'event_count': len(events),
        'source_head_hash': report['tail_sha256'],
        'checkpoint_path': str(checkpoint),
        'checkpoint_sha256': checkpoint_sha256,
        'dependencies': [{
            'path': str(checkpoint),
            'sha256': checkpoint_sha256,
            'bytes': checkpoint.stat().st_size,
        }],
    }
    return descriptor, events


def _parse_value_events(raw, source):
    if not raw:
        return []
    if not raw.endswith(b'\n'):
        raise ValueError(
            f'Value experience journal is not newline terminated: {source.path}'
        )
    events = []
    seen_ids = set()
    seen_keys = set()
    previous_time = None
    for line_number, line in enumerate(raw.splitlines(), start=1):
        if not line:
            raise ValueError(
                f'Value experience journal has a blank line at {line_number}'
            )
        try:
            event = json.loads(line.decode('utf-8'))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError(
                f'Value experience journal has invalid JSON at line {line_number}'
            ) from error
        if not isinstance(event, dict) or not isinstance(event.get('kind'), str):
            raise ValueError(
                f'Value experience event is invalid at line {line_number}'
            )
        observed_at = event.get('observed_at')
        parsed_time = None
        if observed_at is not None:
            if not isinstance(observed_at, str):
                raise ValueError(
                    f'Value experience timestamp is invalid at line {line_number}'
                )
            try:
                parsed_time = datetime.fromisoformat(observed_at)
            except ValueError as error:
                raise ValueError(
                    f'Value experience timestamp is invalid at line {line_number}'
                ) from error
            if previous_time is not None and parsed_time < previous_time:
                raise ValueError('Value experience journal is out of order')
            previous_time = parsed_time
        fallback = f'{event["kind"]}:{_sha256_bytes(canonical(event).encode("utf-8"))}'
        source_event_id = _source_event_id(event, fallback)
        idempotency_key = event.get('idempotency_key') or (
            f'{source.name}:{line_number}:{source_event_id}'
        )
        normalized = _make_normalized_event(
            source,
            line_number,
            source_event_id,
            event['kind'],
            event,
            source_label=(
                event.get('source')
                or event.get('provenance_route')
                or 'value_experience'
            ),
            confidence=event.get('confidence'),
            state_version=event.get('state_version'),
            idempotency_key=idempotency_key,
            recorded_at_utc=observed_at,
        )
        if source_event_id in seen_ids:
            raise ValueError(
                f'Duplicate value experience event id: {source_event_id}'
            )
        if idempotency_key in seen_keys:
            raise ValueError(
                f'Duplicate value experience idempotency key: {idempotency_key}'
            )
        seen_ids.add(source_event_id)
        seen_keys.add(idempotency_key)
        events.append(normalized)
    return events


def _value_source(source):
    raw, source_sha256 = _stable_bytes(source.path)
    events = _parse_value_events(raw, source)
    if _stable_file_sha256(source.path) != source_sha256:
        raise ValueError(
            f'Value experience journal changed while being audited: {source.path}'
        )
    descriptor = {
        'name': source.name,
        'kind': source.kind,
        'path': str(source.path),
        'sha256': source_sha256,
        'bytes': len(raw),
        'event_count': len(events),
        'source_head_hash': None,
        'dependencies': [],
    }
    return descriptor, events


def _read_source(source):
    if source.kind == 'revision_ledger':
        return _revision_source(source)
    if source.kind == 'structural_journal':
        return _structural_source(source)
    if source.kind == 'value_experience':
        return _value_source(source)
    raise ValueError(f'Unsupported growth source kind: {source.kind}')


def _coerce_sources(sources):
    result = []
    names = set()
    for item in sources:
        if isinstance(item, GrowthSource):
            source = item
        elif isinstance(item, dict):
            source = GrowthSource(
                item.get('name'),
                item.get('kind'),
                Path(item.get('path')),
                None if item.get('checkpoint') is None else Path(item['checkpoint']),
            )
        else:
            raise ValueError('Growth sources must be GrowthSource objects or mappings')
        if source.name in names:
            raise ValueError(f'Duplicate growth source name: {source.name}')
        names.add(source.name)
        result.append(source)
    if not result:
        raise ValueError('At least one growth source is required')
    return sorted(result, key=lambda item: (SOURCE_ORDER[item.kind], item.name))


def _chain_events(events):
    parent = ''
    chained = []
    for sequence, event in enumerate(events, start=1):
        body = {
            **event,
            'global_sequence': sequence,
            'parent_hash': parent,
        }
        event_hash = digest((parent + canonical(body)).encode('utf-8'))
        chained.append({**body, 'event_hash': event_hash})
        parent = event_hash
    return chained, parent


def _stable_part(audit):
    return {
        key: audit[key]
        for key in ('ordering', 'sources', 'events', 'summary', 'head_hash')
    }


def build_growth_audit(sources):
    """Read and verify sources, returning a manifest-ready audit."""
    sources = _coerce_sources(sources)
    descriptors = []
    raw_events = []
    for source in sources:
        descriptor, events = _read_source(source)
        descriptors.append(descriptor)
        raw_events.extend(events)
    events, head_hash = _chain_events(raw_events)
    source_counts = {
        descriptor['name']: descriptor['event_count']
        for descriptor in descriptors
    }
    type_counts = {}
    origin_counts = {}
    for event in events:
        type_counts[event['kind']] = type_counts.get(event['kind'], 0) + 1
        origin = event['source']
        origin_counts[origin] = origin_counts.get(origin, 0) + 1
    return {
        'format': FORMAT,
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'ordering': [descriptor['name'] for descriptor in descriptors],
        'sources': descriptors,
        'events': events,
        'summary': {
            'event_count': len(events),
            'source_counts': source_counts,
            'type_counts': dict(sorted(type_counts.items())),
            'origin_counts': dict(sorted(origin_counts.items())),
        },
        'head_hash': head_hash,
    }


def write_growth_manifest(path, sources):
    """Write an atomic growth audit manifest and return its decoded payload."""
    audit = build_growth_audit(sources)
    body = {key: audit[key] for key in _MANIFEST_FIELDS if key != 'sha256'}
    payload = {**body, 'sha256': digest(canonical(body).encode('utf-8'))}
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + '\n',
            encoding='utf-8',
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return payload


def load_growth_manifest(path):
    path = Path(path).resolve()
    try:
        payload = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError('Growth manifest is unreadable') from error
    if not isinstance(payload, dict) or set(payload) != _MANIFEST_FIELDS:
        raise ValueError('Growth manifest fields are invalid')
    body = {key: value for key, value in payload.items() if key != 'sha256'}
    if payload.get('format') != FORMAT or payload.get('sha256') != digest(
        canonical(body).encode('utf-8')
    ):
        raise ValueError('Growth manifest digest mismatch')
    return payload


def verify_growth_manifest(path):
    """Re-read every bound source and reject any drift from the manifest."""
    manifest = load_growth_manifest(path)
    sources = []
    for descriptor in manifest['sources']:
        if not isinstance(descriptor, dict):
            raise ValueError('Growth manifest source descriptor is invalid')
        checkpoint = descriptor.get('checkpoint_path')
        sources.append(GrowthSource(
            descriptor.get('name'),
            descriptor.get('kind'),
            Path(descriptor.get('path')),
            None if checkpoint is None else Path(checkpoint),
        ))
    current = build_growth_audit(sources)
    if _stable_part(current) != _stable_part(manifest):
        raise ValueError('Growth manifest does not match its sources')
    return {**manifest, 'verified': True}


__all__ = [
    'FORMAT',
    'GrowthSource',
    'build_growth_audit',
    'load_growth_manifest',
    'verify_growth_manifest',
    'write_growth_manifest',
]
