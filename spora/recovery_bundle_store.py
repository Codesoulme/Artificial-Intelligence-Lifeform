"""Immutable model recovery bundles with an atomic active-version pointer."""

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import uuid

from .research_file_lock import exclusive_file_lock


BUNDLE_FORMAT = 'spora-recovery-bundle-v1'
POINTER_FORMAT = 'spora-recovery-pointer-v1'
POINTER_ENVELOPE_FORMAT = 'spora-recovery-pointer-v2'
POINTER_NAMES = ('active.json', 'active.json.bak')
BUNDLE_ID = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.:-]{0,79}$')


def _canonical(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(',', ':'),
        allow_nan=False,
    )


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while True:
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _validated_id(value, label):
    if not isinstance(value, str) or BUNDLE_ID.fullmatch(value) is None:
        raise ValueError(f'Invalid {label}')
    return value


def _validated_name(value):
    if not isinstance(value, str) or not value or '\\' in value:
        raise ValueError('Invalid bundle file name')
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in {'', '.', '..'} for part in path.parts):
        raise ValueError('Bundle file path escapes its root')
    if path.as_posix() != value:
        raise ValueError('Bundle file name is not canonical')
    return value


def _fsync_directory(path):
    if os.name == 'nt':
        return
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.tmp-{uuid.uuid4().hex}')
    try:
        with temporary.open('w', encoding='utf-8', newline='\n') as stream:
            json.dump(payload, stream, ensure_ascii=False, sort_keys=True, indent=2)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        if temporary.exists():
            temporary.unlink()


def _safe_remove_tree(path, root):
    path = Path(path).resolve()
    root = Path(root).resolve()
    if not path.is_relative_to(root) or path == root:
        raise ValueError('Refusing to remove a path outside the bundle root')
    if path.exists():
        shutil.rmtree(path)


@contextmanager
def _store_lock(root):
    with exclusive_file_lock(Path(root) / '.recovery-bundle.lock'):
        yield


def _manifest_payload(bundle_id, files, metadata):
    return {
        'format': BUNDLE_FORMAT,
        'bundle_id': bundle_id,
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'files': files,
        'metadata': metadata,
    }


def _validate_pointer(pointer):
    if (
        not isinstance(pointer, dict)
        or pointer.get('format') != POINTER_FORMAT
    ):
        raise ValueError('Recovery pointer format is invalid')
    _validated_id(pointer.get('bundle_id'), 'active bundle id')
    if pointer.get('previous_bundle_id') is not None:
        _validated_id(pointer['previous_bundle_id'], 'previous bundle id')
    manifest_sha256 = pointer.get('manifest_sha256')
    if (
        not isinstance(manifest_sha256, str)
        or re.fullmatch(r'[0-9a-f]{64}', manifest_sha256) is None
    ):
        raise ValueError('Recovery pointer manifest digest is invalid')
    if type(pointer.get('generation')) is not int or pointer['generation'] < 1:
        raise ValueError('Recovery pointer generation is invalid')
    return pointer


def _read_pointer_file(path):
    path = Path(path)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError('Recovery pointer is unreadable') from error
    if isinstance(payload, dict) and payload.get('format') == POINTER_ENVELOPE_FORMAT:
        pointer = payload.get('payload')
        checksum = payload.get('pointer_sha256')
        if (
            not isinstance(checksum, str)
            or hashlib.sha256(_canonical(pointer).encode('utf-8')).hexdigest()
            != checksum
        ):
            raise ValueError('Recovery pointer checksum mismatch')
    else:
        pointer = payload
    return _validate_pointer(pointer)


def _read_pointer_status(root):
    root = Path(root)
    candidates = []
    errors = {}
    for name in POINTER_NAMES:
        try:
            pointer = _read_pointer_file(root / name)
        except ValueError as error:
            errors[name] = str(error)
            continue
        if pointer is not None:
            candidates.append((pointer, name))
    if not candidates:
        if errors:
            raise ValueError(f'No valid recovery pointer: {errors}')
        return None
    candidates.sort(key=lambda item: item[0]['generation'], reverse=True)
    highest, source = candidates[0]
    if (
        len(candidates) > 1
        and candidates[1][0]['generation'] == highest['generation']
        and candidates[1][0] != highest
    ):
        raise ValueError('Recovery pointer replicas disagree at the same generation')
    return {
        'pointer': highest,
        'source': source,
        'fallback': source != POINTER_NAMES[0],
        'valid_sources': [name for _, name in candidates],
        'errors': errors,
    }


def _read_pointer(root):
    status = _read_pointer_status(root)
    return None if status is None else status['pointer']


def _write_pointer_replicas(root, pointer):
    root = Path(root)
    envelope = {
        'format': POINTER_ENVELOPE_FORMAT,
        'pointer_sha256': hashlib.sha256(
            _canonical(pointer).encode('utf-8')
        ).hexdigest(),
        'payload': pointer,
    }
    _write_json(root / POINTER_NAMES[0], envelope)
    backup_error = None
    try:
        _write_json(root / POINTER_NAMES[1], envelope)
    except OSError as error:
        backup_error = str(error)
    return backup_error


def create_bundle(root, bundle_id, files, *, metadata=None):
    """Create an immutable bundle and return its verified manifest summary."""
    root = Path(root)
    bundles = root / 'bundles'
    bundles.mkdir(parents=True, exist_ok=True)
    bundle_id = _validated_id(bundle_id, 'bundle id')
    destination = bundles / bundle_id
    if destination.exists():
        raise FileExistsError(f'Bundle already exists: {bundle_id}')
    if not isinstance(files, dict) or not files:
        raise ValueError('At least one bundle file is required')
    if metadata is not None and not isinstance(metadata, dict):
        raise ValueError('Bundle metadata must be an object')
    normalised = {}
    for name, source in files.items():
        name = _validated_name(name)
        source = Path(source)
        if not source.is_file() or source.is_symlink():
            raise ValueError(f'Bundle source is missing or unsafe: {source}')
        normalised[name] = source
    temporary = bundles / f'.tmp-{uuid.uuid4().hex}'
    temporary.mkdir()
    try:
        rows = []
        for name in sorted(normalised):
            source = normalised[name]
            target = temporary / Path(name)
            target.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            size = 0
            with source.open('rb') as reader, target.open('wb') as writer:
                while True:
                    chunk = reader.read(1024 * 1024)
                    if not chunk:
                        break
                    digest.update(chunk)
                    writer.write(chunk)
                    size += len(chunk)
                writer.flush()
                os.fsync(writer.fileno())
            rows.append({
                'path': name,
                'size': size,
                'sha256': digest.hexdigest(),
            })
        manifest = _manifest_payload(bundle_id, rows, metadata or {})
        manifest_path = temporary / 'manifest.json'
        with manifest_path.open('w', encoding='utf-8', newline='\n') as stream:
            json.dump(manifest, stream, ensure_ascii=False, sort_keys=True, indent=2)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        manifest_sha256 = _sha256(manifest_path)
        os.rename(temporary, destination)
        _fsync_directory(bundles)
        return {
            **manifest,
            'manifest_sha256': manifest_sha256,
            'path': destination,
        }
    except BaseException:
        _safe_remove_tree(temporary, root)
        raise


def inspect_bundle(root, bundle_id):
    """Validate every file in a bundle and return its manifest summary."""
    root = Path(root)
    bundle_id = _validated_id(bundle_id, 'bundle id')
    directory = root / 'bundles' / bundle_id
    manifest_path = directory / 'manifest.json'
    if not directory.is_dir() or not manifest_path.is_file():
        raise ValueError(f'Bundle is missing: {bundle_id}')
    try:
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError('Bundle manifest is unreadable') from error
    if (
        not isinstance(manifest, dict)
        or manifest.get('format') != BUNDLE_FORMAT
        or manifest.get('bundle_id') != bundle_id
        or not isinstance(manifest.get('files'), list)
        or not isinstance(manifest.get('metadata'), dict)
    ):
        raise ValueError('Bundle manifest format is invalid')
    expected_paths = {'manifest.json'}
    for row in manifest['files']:
        if not isinstance(row, dict):
            raise ValueError('Bundle file entry is invalid')
        name = _validated_name(row.get('path'))
        if name in expected_paths:
            raise ValueError('Bundle contains a duplicate file path')
        expected_paths.add(name)
        path = directory / Path(name)
        if (
            not path.is_file()
            or path.is_symlink()
            or path.stat().st_size != row.get('size')
            or _sha256(path) != row.get('sha256')
        ):
            raise ValueError(f'Bundle file verification failed: {name}')
    actual_paths = {
        path.relative_to(directory).as_posix()
        for path in directory.rglob('*')
        if path.is_file() or path.is_symlink()
    }
    if actual_paths != expected_paths:
        raise ValueError('Bundle contains unexpected or missing files')
    return {
        **manifest,
        'manifest_sha256': _sha256(manifest_path),
        'path': directory,
    }


def activate_bundle(root, bundle_id, *, expected_manifest_sha256=None,
                    expected_current_bundle_id=None):
    """Atomically point the store at a fully verified immutable bundle."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with _store_lock(root):
        current = _read_pointer(root)
        if (
            expected_current_bundle_id is not None
            and (current or {}).get('bundle_id') != expected_current_bundle_id
        ):
            raise ValueError('Active recovery bundle changed during activation')
        bundle = inspect_bundle(root, bundle_id)
        if (
            expected_manifest_sha256 is not None
            and bundle['manifest_sha256'] != expected_manifest_sha256
        ):
            raise ValueError('Recovery bundle manifest changed before activation')
        pointer = {
            'format': POINTER_FORMAT,
            'bundle_id': bundle_id,
            'manifest_sha256': bundle['manifest_sha256'],
            'previous_bundle_id': (
                current['bundle_id'] if current is not None else None
            ),
            'generation': (
                current['generation'] + 1 if current is not None else 1
            ),
            'activated_at_utc': datetime.now(timezone.utc).isoformat(),
        }
        backup_error = _write_pointer_replicas(root, pointer)
        if backup_error is not None:
            pointer = {**pointer, 'backup_write_error': backup_error}
        return pointer


def load_active_bundle(root):
    """Load and fully verify the currently active recovery bundle."""
    root = Path(root)
    with _store_lock(root):
        status = _read_pointer_status(root)
        if status is None:
            raise ValueError('No active recovery bundle')
        pointer = status['pointer']
        bundle = inspect_bundle(root, pointer['bundle_id'])
        if bundle['manifest_sha256'] != pointer['manifest_sha256']:
            raise ValueError('Active recovery bundle differs from its pointer')
        return {
            'pointer': pointer,
            'bundle': bundle,
            'pointer_source': status['source'],
            'pointer_fallback': status['fallback'],
            'pointer_valid_sources': status['valid_sources'],
            'pointer_errors': status['errors'],
        }


def rollback_bundle(root, *, expected_active_bundle_id=None):
    """Atomically activate the previous bundle while retaining the current one."""
    root = Path(root)
    with _store_lock(root):
        current = _read_pointer(root)
        if current is None:
            raise ValueError('No active recovery bundle')
        if (
            expected_active_bundle_id is not None
            and current['bundle_id'] != expected_active_bundle_id
        ):
            raise ValueError('Active recovery bundle changed before rollback')
        previous_id = current.get('previous_bundle_id')
        if previous_id is None:
            raise ValueError('No previous recovery bundle')
        previous = inspect_bundle(root, previous_id)
        pointer = {
            'format': POINTER_FORMAT,
            'bundle_id': previous_id,
            'manifest_sha256': previous['manifest_sha256'],
            'previous_bundle_id': current['bundle_id'],
            'generation': current['generation'] + 1,
            'activated_at_utc': datetime.now(timezone.utc).isoformat(),
        }
        backup_error = _write_pointer_replicas(root, pointer)
        if backup_error is not None:
            pointer = {**pointer, 'backup_write_error': backup_error}
        return pointer
