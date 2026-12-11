"""Integrity receipts for externally sourced memory candidates."""

from datetime import datetime, timezone
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import uuid


FORMAT = 'spora-source-receipt-v1'


def content_digest(content):
    return hashlib.sha256(content.encode('utf-8')).hexdigest()


def _payload(receipt):
    return {
        'format': receipt['format'],
        'source_kind': receipt['source_kind'],
        'content_sha256': receipt['content_sha256'],
        'receipt_id': receipt['receipt_id'],
        'issued_at_utc': receipt['issued_at_utc'],
    }


def _signature(payload, key):
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return hmac.new(key, encoded, hashlib.sha256).hexdigest()


def create_receipt(content, *, source_kind, key, receipt_id=None, issued_at_utc=None):
    if not isinstance(key, bytes) or len(key) < 32:
        raise ValueError('Receipt key must contain at least 32 bytes')
    if source_kind not in {'tool_receipt', 'document', 'web', 'model_inference'}:
        raise ValueError('Unsupported receipt source')
    payload = {
        'format': FORMAT,
        'source_kind': source_kind,
        'content_sha256': content_digest(content),
        'receipt_id': receipt_id or uuid.uuid4().hex,
        'issued_at_utc': issued_at_utc or datetime.now(timezone.utc).isoformat(),
    }
    return {**payload, 'signature': _signature(payload, key)}


def verify_receipt(receipt, content, *, key, expected_source_kind=None):
    if not isinstance(receipt, dict) or receipt.get('format') != FORMAT:
        return False
    try:
        payload = _payload(receipt)
        signature = receipt['signature']
    except KeyError:
        return False
    if expected_source_kind is not None and payload['source_kind'] != expected_source_kind:
        return False
    if payload['content_sha256'] != content_digest(content):
        return False
    expected = _signature(payload, key)
    return hmac.compare_digest(str(signature), expected)


def load_or_create_receipt_key(path):
    path = Path(path)
    if path.exists():
        key = path.read_bytes()
        if len(key) < 32:
            raise ValueError('Receipt key file is too short')
        return key
    path.parent.mkdir(parents=True, exist_ok=True)
    key = secrets.token_bytes(32)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_bytes(key)
    os.replace(temporary, path)
    return key
