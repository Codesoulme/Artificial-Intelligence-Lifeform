"""Bind a runtime ledger to the exact files and values that produced it."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from spora.event_ledger import canonical


FORMAT = 'spora-runtime-binding-v1'


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def create_binding(root: Path, files: dict[str, Path], values: dict | None = None) -> dict:
    root = Path(root).resolve()
    records = {}
    for label, path in sorted(files.items()):
        if not isinstance(label, str) or not label:
            raise ValueError('Runtime binding labels must be nonempty strings')
        resolved = Path(path).resolve()
        if not resolved.is_file():
            raise ValueError(f'Runtime binding file is unavailable: {resolved}')
        try:
            relative = resolved.relative_to(root)
        except ValueError:
            raise ValueError(f'Runtime binding file is outside root: {resolved}') from None
        records[label] = {
            'path': relative.as_posix(),
            'sha256': file_sha256(resolved),
        }
    return {
        'format': FORMAT,
        'files': records,
        'values': dict(values or {}),
    }


def binding_sha256(binding: dict) -> str:
    return hashlib.sha256(canonical(binding).encode('utf-8')).hexdigest()


def save_binding(path: Path, binding: dict) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = binding_sha256(binding)
    payload = dict(binding, binding_sha256=digest)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return digest


def load_binding(path: Path) -> tuple[dict, str]:
    payload = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(payload, dict) or payload.get('format') != FORMAT:
        raise ValueError('Invalid runtime binding format')
    recorded = payload.pop('binding_sha256', None)
    actual = binding_sha256(payload)
    if recorded != actual:
        raise ValueError('Runtime binding digest mismatch')
    return payload, actual


def verify_binding(binding: dict, root: Path, *, expected_values: dict | None = None) -> str:
    if binding.get('format') != FORMAT or not isinstance(binding.get('files'), dict):
        raise ValueError('Invalid runtime binding')
    if expected_values is not None and binding.get('values') != expected_values:
        raise ValueError('Runtime binding values changed')
    root = Path(root).resolve()
    for label, record in binding['files'].items():
        if (not isinstance(record, dict) or set(record) != {'path', 'sha256'}
                or not isinstance(record['path'], str) or not isinstance(record['sha256'], str)):
            raise ValueError(f'Invalid runtime binding record: {label}')
        path = (root / record['path']).resolve()
        try:
            path.relative_to(root)
        except ValueError:
            raise ValueError(f'Runtime binding path escapes root: {label}') from None
        if not path.is_file():
            raise ValueError(f'Runtime binding path is unavailable: {label}')
        if file_sha256(path) != record['sha256']:
            raise ValueError(f'Runtime binding file changed: {label}')
    return binding_sha256(binding)
