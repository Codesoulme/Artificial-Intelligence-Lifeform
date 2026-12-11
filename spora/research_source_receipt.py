"""Integrity receipts for externally sourced memory candidates."""

from datetime import datetime, timezone
import base64
import binascii
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import uuid

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

FORMAT_HMAC = 'spora-source-receipt-v1'
FORMAT_ED25519 = 'spora-source-receipt-v2'


def content_digest(content):
    return hashlib.sha256(content.encode('utf-8')).hexdigest()


def _payload(receipt):
    payload = {
        'format': receipt['format'],
        'source_kind': receipt['source_kind'],
        'content_sha256': receipt['content_sha256'],
        'receipt_id': receipt['receipt_id'],
        'issued_at_utc': receipt['issued_at_utc'],
    }
    if receipt['format'] == FORMAT_ED25519:
        payload['signer_id'] = receipt['signer_id']
        payload['public_key_sha256'] = receipt['public_key_sha256']
    return payload


def _signature(payload, key):
    return hmac.new(key, _canonical(payload), hashlib.sha256).hexdigest()


def _canonical(payload):
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')


def canonical_payload(payload):
    return _canonical(payload)


def public_key_fingerprint(public_key):
    encoded = public_key.public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    return hashlib.sha256(encoded).hexdigest()


def create_receipt(content, *, source_kind, key, receipt_id=None, issued_at_utc=None):
    if not isinstance(key, bytes) or len(key) < 32:
        raise ValueError('Receipt key must contain at least 32 bytes')
    if source_kind not in {'tool_receipt', 'document', 'web', 'model_inference'}:
        raise ValueError('Unsupported receipt source')
    payload = {
        'format': FORMAT_HMAC,
        'source_kind': source_kind,
        'content_sha256': content_digest(content),
        'receipt_id': receipt_id or uuid.uuid4().hex,
        'issued_at_utc': issued_at_utc or datetime.now(timezone.utc).isoformat(),
    }
    return {**payload, 'signature': _signature(payload, key)}


def create_ed25519_receipt(content, *, source_kind, private_key, signer_id,
                           receipt_id=None, issued_at_utc=None):
    if not isinstance(private_key, Ed25519PrivateKey):
        raise ValueError('An Ed25519 private key is required')
    if not isinstance(signer_id, str) or not signer_id.strip():
        raise ValueError('A nonempty signer id is required')
    if source_kind not in {'tool_receipt', 'document', 'web', 'model_inference'}:
        raise ValueError('Unsupported receipt source')
    public_key = private_key.public_key()
    payload = {
        'format': FORMAT_ED25519,
        'source_kind': source_kind,
        'content_sha256': content_digest(content),
        'receipt_id': receipt_id or uuid.uuid4().hex,
        'issued_at_utc': issued_at_utc or datetime.now(timezone.utc).isoformat(),
        'signer_id': signer_id,
        'public_key_sha256': public_key_fingerprint(public_key),
    }
    signature = private_key.sign(_canonical(payload))
    return {
        **payload,
        'signature': base64.urlsafe_b64encode(signature).decode('ascii'),
    }


def verify_receipt(receipt, content, *, key=None, public_key=None,
                   expected_source_kind=None, expected_signer_id=None):
    if not isinstance(receipt, dict):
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
    if payload['format'] == FORMAT_HMAC:
        if not isinstance(key, bytes) or len(key) < 32:
            return False
        expected = _signature(payload, key)
        return hmac.compare_digest(str(signature), expected)
    if payload['format'] == FORMAT_ED25519:
        if not isinstance(public_key, Ed25519PublicKey):
            return False
        if expected_signer_id is not None and payload['signer_id'] != expected_signer_id:
            return False
        if payload['public_key_sha256'] != public_key_fingerprint(public_key):
            return False
        try:
            decoded = base64.urlsafe_b64decode(signature.encode('ascii'))
            public_key.verify(decoded, _canonical(payload))
        except (InvalidSignature, ValueError, UnicodeError, binascii.Error):
            return False
        return True
    return False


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


def load_or_create_ed25519_keypair(private_path, public_path):
    private_path, public_path = Path(private_path), Path(public_path)
    if private_path.exists() or public_path.exists():
        if not private_path.exists() or not public_path.exists():
            raise ValueError('Ed25519 keypair requires both private and public files')
        private_key = serialization.load_pem_private_key(private_path.read_bytes(), password=None)
        public_key = serialization.load_pem_public_key(public_path.read_bytes())
        if not isinstance(private_key, Ed25519PrivateKey) or not isinstance(public_key, Ed25519PublicKey):
            raise ValueError('Receipt keypair has the wrong algorithm')
        if public_key_fingerprint(private_key.public_key()) != public_key_fingerprint(public_key):
            raise ValueError('Ed25519 private and public keys do not match')
        return private_key, public_key
    private_path.parent.mkdir(parents=True, exist_ok=True)
    public_path.parent.mkdir(parents=True, exist_ok=True)
    private_key = Ed25519PrivateKey.generate()
    public_key = private_key.public_key()
    private_bytes = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    public_bytes = public_key.public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    for path, value in ((private_path, private_bytes), (public_path, public_bytes)):
        temporary = path.with_name(path.name + '.tmp')
        temporary.write_bytes(value)
        os.replace(temporary, path)
    return private_key, public_key
