"""Append-only journal for structural memory observations."""

from hashlib import sha256
import json
import os
from pathlib import Path

from .durable import RevisionConflict


FORMAT = 'spora-structural-journal-v1'
EVENT_SCHEMA_VERSION = 2
_ZERO_SHA256 = '0' * 64
_HEADER_FIELDS = {
    'format',
    'kind',
    'base_checkpoint_sha256',
    'sha256',
}
_ENTRY_FIELDS = {
    'format',
    'kind',
    'sequence',
    'base_checkpoint_sha256',
    'parent_sha256',
    'event',
    'sha256',
}
_FINITE_FIELDS = {
    'key',
    'value',
    'source',
    'quality',
    'valid_at',
    'cursor_before',
    'cursor_after',
    'pages_before',
    'pages_after',
    'action',
}
_STRUCTURED_TEXT_FIELDS = {
    'key',
    'identity_text',
    'fact_text',
    'query_text',
    'minimum_write_strength',
    'replace_existing',
    'revision_after',
    'identity_length',
    'fact_length',
}
_STRUCTURED_RELATION_FIELDS = {
    'entity',
    'relation',
    'identity_text',
    'fact_text',
    'query_text',
    'minimum_write_strength',
    'replace_existing',
    'retain_previous',
    'revision_after',
    'identity_length',
    'fact_length',
}
_HISTORICAL_FIELDS = {
    'key',
    'event',
    'value',
    'valid_at',
    'decision',
}


def file_sha256(path):
    digest = sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def journal_path(checkpoint):
    return Path(str(Path(checkpoint)) + '.journal.jsonl')


def _digest(payload):
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(',', ':'),
    ).encode('utf-8')
    return sha256(encoded).hexdigest()


def _read_lines(path):
    raw = Path(path).read_bytes()
    if not raw:
        raise ValueError('Structural journal is empty')
    if not raw.endswith(b'\n'):
        raise ValueError('Structural journal is not newline terminated')
    return raw.splitlines()


def event_kind(event):
    if not isinstance(event, dict):
        raise ValueError('Structural journal event must be an object')
    if 'kind' not in event:
        if set(event) - {'schema_version'} != _FINITE_FIELDS:
            raise ValueError('Legacy structural journal event is invalid')
        if 'schema_version' in event and (
            type(event['schema_version']) is not int
            or not 1 <= event['schema_version'] <= EVENT_SCHEMA_VERSION
        ):
            raise ValueError('Structural journal event schema is unsupported')
        return 'finite_observation'
    kind = event.get('kind')
    body = set(event) - {'kind', 'schema_version'}
    if kind == 'structured_relation' and 'novelty_basis' in body:
        if event['novelty_basis'] != 'fact_content_v1' or event.get('schema_version') != 2:
            raise ValueError('Unsupported relation novelty basis')
        body.remove('novelty_basis')
    fields = {
        'finite_observation': _FINITE_FIELDS,
        'structured_text': _STRUCTURED_TEXT_FIELDS,
        'structured_relation': _STRUCTURED_RELATION_FIELDS,
        'historical_resolution': _HISTORICAL_FIELDS,
    }
    if kind not in fields or body != fields[kind]:
        raise ValueError('Structural journal event fields are invalid')
    if 'schema_version' in event and (
        type(event['schema_version']) is not int
        or not 1 <= event['schema_version'] <= EVENT_SCHEMA_VERSION
    ):
        raise ValueError('Structural journal event schema is unsupported')
    return kind


def event_schema_version(event):
    event_kind(event)
    return int(event.get('schema_version', 1))


def load_journal(path, expected_base_sha256):
    path = Path(path)
    rows = []
    previous = _ZERO_SHA256
    for index, raw in enumerate(_read_lines(path)):
        try:
            row = json.loads(raw.decode('utf-8'))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError('Structural journal contains invalid JSON') from error
        if not isinstance(row, dict):
            raise ValueError('Structural journal rows must be objects')
        if index == 0:
            if set(row) != _HEADER_FIELDS or row.get('kind') != 'header':
                raise ValueError('Structural journal header is invalid')
        elif set(row) != _ENTRY_FIELDS or row.get('kind') != 'event':
            raise ValueError('Structural journal event is invalid')
        if (
            row.get('format') != FORMAT
            or row.get('base_checkpoint_sha256') != expected_base_sha256
        ):
            raise ValueError('Structural journal belongs to another checkpoint')
        claimed = row.get('sha256')
        body = {key: value for key, value in row.items() if key != 'sha256'}
        if claimed != _digest(body):
            raise ValueError('Structural journal row digest mismatch')
        if index:
            if (
                row.get('sequence') != index
                or row.get('parent_sha256') != previous
                or not isinstance(row.get('event'), dict)
            ):
                raise ValueError('Structural journal chain is invalid')
            event_kind(row['event'])
            rows.append(row)
        previous = claimed
    return {
        'events': rows,
        'event_count': len(rows),
        'digest': file_sha256(path),
        'tail_sha256': previous,
    }


def ensure_journal(checkpoint, base_sha256):
    path = journal_path(checkpoint)
    if path.exists():
        load_journal(path, base_sha256)
        return path
    header = {
        'format': FORMAT,
        'kind': 'header',
        'base_checkpoint_sha256': base_sha256,
    }
    header['sha256'] = _digest(header)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(
            path,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL,
            0o600,
        )
    except FileExistsError:
        load_journal(path, base_sha256)
        return path
    try:
        with os.fdopen(descriptor, 'w', encoding='utf-8', newline='\n') as stream:
            stream.write(json.dumps(header, ensure_ascii=False, sort_keys=True))
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
    except Exception:
        path.unlink(missing_ok=True)
        raise
    return path


def append_event(
    path,
    *,
    expected_digest,
    base_checkpoint_sha256,
    event,
):
    path = Path(path)
    loaded = load_journal(path, base_checkpoint_sha256)
    if loaded['digest'] != expected_digest:
        raise RevisionConflict('Structural journal changed; reload before writing')
    event = dict(event)
    event.setdefault('schema_version', EVENT_SCHEMA_VERSION)
    event_kind(event)
    entry = {
        'format': FORMAT,
        'kind': 'event',
        'sequence': loaded['event_count'] + 1,
        'base_checkpoint_sha256': base_checkpoint_sha256,
        'parent_sha256': loaded['tail_sha256'],
        'event': event,
    }
    entry['sha256'] = _digest(entry)
    with path.open('a', encoding='utf-8', newline='\n') as stream:
        stream.write(json.dumps(entry, ensure_ascii=False, sort_keys=True))
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    return entry, file_sha256(path)


def audit_journal(path, expected_base_sha256):
    loaded = load_journal(path, expected_base_sha256)
    schema_versions = {}
    kinds = {}
    legacy = 0
    for row in loaded['events']:
        event = row['event']
        version = event_schema_version(event)
        kind = event_kind(event)
        schema_versions[str(version)] = (
            schema_versions.get(str(version), 0) + 1
        )
        kinds[kind] = kinds.get(kind, 0) + 1
        legacy += int(version < EVENT_SCHEMA_VERSION)
    return {
        **loaded,
        'schema_versions': schema_versions,
        'kinds': kinds,
        'legacy_events': legacy,
    }


def migrate_journal(
    path,
    *,
    expected_digest,
    base_checkpoint_sha256,
    output=None,
):
    path = Path(path)
    loaded = load_journal(path, base_checkpoint_sha256)
    if loaded['digest'] != expected_digest:
        raise RevisionConflict('Structural journal changed; reload before migrating')
    header = {
        'format': FORMAT,
        'kind': 'header',
        'base_checkpoint_sha256': base_checkpoint_sha256,
    }
    header['sha256'] = _digest(header)
    previous = header['sha256']
    rows = [header]
    for sequence, row in enumerate(loaded['events'], start=1):
        event = dict(row['event'])
        event.setdefault('kind', 'finite_observation')
        event['schema_version'] = EVENT_SCHEMA_VERSION
        event_kind(event)
        entry = {
            'format': FORMAT,
            'kind': 'event',
            'sequence': sequence,
            'base_checkpoint_sha256': base_checkpoint_sha256,
            'parent_sha256': previous,
            'event': event,
        }
        entry['sha256'] = _digest(entry)
        previous = entry['sha256']
        rows.append(entry)
    destination = path if output is None else Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(
        f'.{destination.name}.{os.getpid()}.tmp'
    )
    try:
        with temporary.open('w', encoding='utf-8', newline='\n') as stream:
            for row in rows:
                stream.write(
                    json.dumps(row, ensure_ascii=False, sort_keys=True)
                )
                stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        if output is None:
            os.replace(temporary, destination)
        else:
            os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return audit_journal(destination, base_checkpoint_sha256)
