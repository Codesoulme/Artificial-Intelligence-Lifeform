"""Atomic manifest for structural checkpoint and journal generations."""

from hashlib import sha256
import json
import os
from pathlib import Path
import re


FORMAT = 'spora-structural-profile-manifest-v1'
_FIELDS = {
    'format',
    'generation',
    'checkpoint',
    'checkpoint_sha256',
    'journal',
    'previous_manifest_sha256',
    'sha256',
}


def manifest_path(profile):
    return Path(str(Path(profile)) + '.state.json')


def file_sha256(path):
    digest = sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _digest(payload):
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(',', ':'),
    ).encode('utf-8')
    return sha256(encoded).hexdigest()


def _resolve_relative(profile, value):
    if not isinstance(value, str) or not value:
        raise ValueError('Structural profile manifest path is invalid')
    root = Path(profile).resolve().parent
    path = (root / value).resolve()
    if path != root and root not in path.parents:
        raise ValueError('Structural profile manifest path escapes its root')
    return path


def load_manifest(profile):
    path = manifest_path(profile)
    if not path.exists():
        return None
    try:
        row = json.loads(path.read_text(encoding='utf-8'))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError('Structural profile manifest is invalid') from error
    if not isinstance(row, dict) or set(row) != _FIELDS:
        raise ValueError('Structural profile manifest fields are invalid')
    claimed = row.get('sha256')
    body = {key: value for key, value in row.items() if key != 'sha256'}
    if claimed != _digest(body) or row.get('format') != FORMAT:
        raise ValueError('Structural profile manifest digest mismatch')
    if type(row.get('generation')) is not int or row['generation'] < 1:
        raise ValueError('Structural profile generation is invalid')
    checkpoint = _resolve_relative(profile, row.get('checkpoint'))
    journal = _resolve_relative(profile, row.get('journal'))
    if not checkpoint.is_file() or not journal.is_file():
        raise ValueError('Structural profile generation files are missing')
    if file_sha256(checkpoint) != row.get('checkpoint_sha256'):
        raise ValueError('Structural profile checkpoint digest mismatch')
    previous = row.get('previous_manifest_sha256')
    if previous is not None and (
        not isinstance(previous, str)
        or len(previous) != 64
        or any(character not in '0123456789abcdef' for character in previous)
    ):
        raise ValueError('Structural profile parent manifest digest is invalid')
    return {
        **row,
        'manifest': path,
        'checkpoint_path': checkpoint,
        'journal_path': journal,
    }


def publish_manifest(
    profile,
    *,
    checkpoint,
    journal,
    generation,
    previous_manifest_sha256=None,
):
    profile = Path(profile).resolve()
    root = profile.parent
    checkpoint = Path(checkpoint).resolve()
    journal = Path(journal).resolve()
    for path in (checkpoint, journal):
        if path != root and root not in path.parents:
            raise ValueError('Structural profile generation escapes its root')
        if not path.is_file():
            raise ValueError('Structural profile generation file is missing')
    body = {
        'format': FORMAT,
        'generation': generation,
        'checkpoint': checkpoint.relative_to(root).as_posix(),
        'checkpoint_sha256': file_sha256(checkpoint),
        'journal': journal.relative_to(root).as_posix(),
        'previous_manifest_sha256': previous_manifest_sha256,
    }
    if type(generation) is not int or generation < 1:
        raise ValueError('Structural profile generation is invalid')
    row = {**body, 'sha256': _digest(body)}
    path = manifest_path(profile)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    try:
        with temporary.open('w', encoding='utf-8', newline='\n') as stream:
            json.dump(row, stream, ensure_ascii=False, sort_keys=True)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return load_manifest(profile)


def cleanup_generations(profile, *, active_generation, keep=2):
    if (
        type(active_generation) is not int
        or active_generation < 1
        or type(keep) is not int
        or keep < 1
    ):
        raise ValueError('Generation cleanup settings are invalid')
    profile = Path(profile).resolve()
    root = profile.parent
    root_pattern = re.compile(
        rf'^{re.escape(profile.name)}\.generation-(\d{{8}})\.pt$'
    )
    nested_root = root / f'{profile.name}.generations'
    nested_pattern = re.compile(r'^snapshot-(\d{8})\.pt$')
    deleted = []
    cutoff = active_generation - keep
    candidates = list(root.glob(f'{profile.name}.generation-*.pt'))
    if nested_root.is_dir():
        candidates.extend(nested_root.glob('snapshot-*.pt'))
    for checkpoint in candidates:
        match = root_pattern.fullmatch(checkpoint.name)
        if match is None:
            match = nested_pattern.fullmatch(checkpoint.name)
        if match is None:
            continue
        generation = int(match.group(1))
        if generation > cutoff:
            continue
        resolved = checkpoint.resolve()
        if resolved.parent not in (root, nested_root.resolve()):
            raise ValueError('Generation cleanup path escapes its root')
        journal = Path(str(resolved) + '.journal.jsonl')
        resolved.unlink()
        journal.unlink(missing_ok=True)
        deleted.append(str(resolved))
    return deleted
