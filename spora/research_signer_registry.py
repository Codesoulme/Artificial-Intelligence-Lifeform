"""Trusted Ed25519 signer registry for source receipts."""

import base64
import binascii
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from .research_file_lock import exclusive_file_lock
from .research_root_trust import resolve_root_key, verify_root_policy
from .research_source_receipt import (
    canonical_payload, public_key_fingerprint, verify_receipt,
)


FORMAT = 'spora-signer-registry-v1'
MANIFEST_FORMAT = 'spora-signer-registry-manifest-v1'
SOURCE_KINDS = {'tool_receipt', 'document', 'web', 'model_inference'}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def parse_utc(value):
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError('Registry timestamps require timezone information')
    return parsed.astimezone(timezone.utc)


def create_registry_manifest(registry_payload, *, root_private_key, root_signer_id):
    if not isinstance(root_private_key, Ed25519PrivateKey):
        raise ValueError('Registry manifest requires an Ed25519 private key')
    if not isinstance(root_signer_id, str) or not root_signer_id.strip():
        raise ValueError('Registry root signer id is required')
    if registry_payload.get('format') != FORMAT or not isinstance(registry_payload.get('signers'), dict):
        raise ValueError('Invalid registry payload')
    registry_bytes = canonical_payload(registry_payload)
    payload = {
        'format': MANIFEST_FORMAT,
        'root_signer_id': root_signer_id,
        'root_public_key_sha256': public_key_fingerprint(root_private_key.public_key()),
        'registry_sha256': hashlib.sha256(registry_bytes).hexdigest(),
        'registry_signer_count': len(registry_payload['signers']),
        'issued_at_utc': utc_now(),
        'registry_json': base64.urlsafe_b64encode(registry_bytes).decode('ascii'),
    }
    signature = root_private_key.sign(canonical_payload(payload))
    return {
        **payload,
        'signature': base64.urlsafe_b64encode(signature).decode('ascii'),
    }


def verify_registry_manifest(manifest, *, root_public_key):
    if not isinstance(manifest, dict) or manifest.get('format') != MANIFEST_FORMAT:
        raise ValueError('Invalid registry manifest format')
    if not isinstance(root_public_key, Ed25519PublicKey):
        raise ValueError('Registry manifest requires an Ed25519 public key')
    required = {
        'format', 'root_signer_id', 'root_public_key_sha256',
        'registry_sha256', 'registry_signer_count', 'issued_at_utc',
        'registry_json', 'signature',
    }
    if not required <= set(manifest):
        raise ValueError('Registry manifest is missing required fields')
    payload = {
        key: manifest[key] for key in (
            'format', 'root_signer_id', 'root_public_key_sha256',
            'registry_sha256', 'registry_signer_count', 'issued_at_utc',
            'registry_json',
        )
    }
    if payload['root_public_key_sha256'] != public_key_fingerprint(root_public_key):
        raise ValueError('Registry manifest root key does not match')
    try:
        signature = base64.urlsafe_b64decode(manifest['signature'].encode('ascii'))
        root_public_key.verify(signature, canonical_payload(payload))
    except (KeyError, InvalidSignature, ValueError, UnicodeError, binascii.Error) as error:
        raise ValueError('Registry manifest signature is invalid') from error
    try:
        registry_bytes = base64.urlsafe_b64decode(payload['registry_json'].encode('ascii'))
    except (ValueError, UnicodeError, binascii.Error) as error:
        raise ValueError('Registry manifest payload is invalid') from error
    if hashlib.sha256(registry_bytes).hexdigest() != payload['registry_sha256']:
        raise ValueError('Registry manifest content hash does not match')
    registry = json.loads(registry_bytes.decode('utf-8'))
    if registry.get('format') != FORMAT or not isinstance(registry.get('signers'), dict):
        raise ValueError('Registry manifest contains an invalid registry')
    if len(registry['signers']) != payload['registry_signer_count']:
        raise ValueError('Registry manifest signer count does not match')
    return registry


def verify_registry_manifest_with_policy(manifest, *, root_policy, trusted_fingerprints=None,
                                         previous_policy=None, at_utc=None):
    verify_root_policy(
        root_policy,
        trusted_fingerprints=trusted_fingerprints,
        previous_policy=previous_policy,
        at_utc=at_utc,
    )
    fingerprint = manifest.get('root_public_key_sha256')
    if not isinstance(fingerprint, str):
        raise ValueError('Registry manifest root fingerprint is missing')
    _, public_key = resolve_root_key(root_policy, fingerprint=fingerprint)
    return verify_registry_manifest(manifest, root_public_key=public_key)


class SignerRegistry:
    def __init__(self, path):
        self.path = Path(path)

    @property
    def lock_path(self):
        return self.path.with_name(self.path.name + '.lock')

    def _empty(self):
        return {'format': FORMAT, 'signers': {}}

    def load(self):
        if not self.path.exists():
            return self._empty()
        payload = json.loads(self.path.read_text(encoding='utf-8'))
        if payload.get('format') != FORMAT or not isinstance(payload.get('signers'), dict):
            raise ValueError('Invalid signer registry')
        return payload

    def save(self, payload):
        if payload.get('format') != FORMAT or not isinstance(payload.get('signers'), dict):
            raise ValueError('Invalid signer registry')
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(self.path.name + '.tmp')
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + '\n',
            encoding='utf-8',
        )
        os.replace(temporary, self.path)

    def export_manifest(self, *, root_private_key, root_signer_id):
        return create_registry_manifest(
            self.load(),
            root_private_key=root_private_key,
            root_signer_id=root_signer_id,
        )

    def install_manifest(self, manifest, *, root_public_key):
        registry = verify_registry_manifest(manifest, root_public_key=root_public_key)
        with exclusive_file_lock(self.lock_path):
            self.save(registry)
        return registry

    def register(self, signer_id, public_key, *, source_kinds, valid_from_utc=None):
        if not isinstance(signer_id, str) or not signer_id.strip():
            raise ValueError('Signer id is required')
        if not isinstance(public_key, Ed25519PublicKey):
            raise ValueError('Ed25519 public key is required')
        source_kinds = set(source_kinds)
        if not source_kinds or not source_kinds <= SOURCE_KINDS:
            raise ValueError('Invalid signer source scopes')
        fingerprint = public_key_fingerprint(public_key)
        with exclusive_file_lock(self.lock_path):
            payload = self.load()
            entries = payload['signers'].setdefault(signer_id, [])
            if any(entry['status'] == 'active' for entry in entries):
                raise ValueError('Signer already has an active key; rotate it instead')
            generation = max((entry.get('generation', 0) for entry in entries), default=0) + 1
            entries.append({
                'fingerprint': fingerprint,
                'public_key_pem': public_key.public_bytes(
                    encoding=serialization.Encoding.PEM,
                    format=serialization.PublicFormat.SubjectPublicKeyInfo,
                ).decode('ascii'),
                'source_kinds': sorted(source_kinds),
                'status': 'active',
                'valid_from_utc': valid_from_utc or utc_now(),
                'valid_to_utc': None,
                'generation': generation,
                'reason': None,
            })
            self.save(payload)
        return fingerprint

    def rotate(self, signer_id, public_key, *, source_kinds, reason='rotation'):
        if not isinstance(public_key, Ed25519PublicKey):
            raise ValueError('Ed25519 public key is required')
        source_kinds = set(source_kinds)
        if not source_kinds or not source_kinds <= SOURCE_KINDS:
            raise ValueError('Invalid signer source scopes')
        fingerprint = public_key_fingerprint(public_key)
        with exclusive_file_lock(self.lock_path):
            payload = self.load()
            entries = payload['signers'].get(signer_id, [])
            active = [entry for entry in entries if entry['status'] == 'active']
            if not active:
                raise KeyError('Signer has no active key')
            now = utc_now()
            for entry in active:
                entry['status'] = 'retired'
                entry['valid_to_utc'] = now
                entry['reason'] = reason
            generation = max(entry.get('generation', 0) for entry in entries) + 1
            entries.append({
                'fingerprint': fingerprint,
                'public_key_pem': public_key.public_bytes(
                    encoding=serialization.Encoding.PEM,
                    format=serialization.PublicFormat.SubjectPublicKeyInfo,
                ).decode('ascii'),
                'source_kinds': sorted(source_kinds),
                'status': 'active',
                'valid_from_utc': now,
                'valid_to_utc': None,
                'generation': generation,
                'reason': None,
            })
            self.save(payload)
        return fingerprint

    def revoke(self, signer_id, *, reason='revoked', fingerprint=None):
        with exclusive_file_lock(self.lock_path):
            payload = self.load()
            entries = payload['signers'].get(signer_id, [])
            active = [
                entry for entry in entries
                if entry['status'] == 'active'
                and (fingerprint is None or entry['fingerprint'] == fingerprint)
            ]
            if not active:
                raise KeyError('No matching active signer key')
            now = utc_now()
            for entry in active:
                entry['status'] = 'revoked'
                entry['valid_to_utc'] = now
                entry['reason'] = reason
            self.save(payload)
        return len(active)

    def resolve(self, signer_id, *, source_kind, at_utc):
        payload = self.load()
        moment = parse_utc(at_utc)
        for entry in reversed(payload['signers'].get(signer_id, [])):
            if entry['status'] != 'active' or source_kind not in entry['source_kinds']:
                continue
            if moment < parse_utc(entry['valid_from_utc']):
                continue
            if entry.get('valid_to_utc') is not None and moment > parse_utc(entry['valid_to_utc']):
                continue
            public_key = serialization.load_pem_public_key(entry['public_key_pem'].encode('ascii'))
            if not isinstance(public_key, Ed25519PublicKey):
                raise ValueError('Registry entry is not Ed25519')
            return entry, public_key
        return None

    def verify(self, receipt, content, *, expected_source_kind):
        if not isinstance(receipt, dict) or receipt.get('format') != 'spora-source-receipt-v2':
            return False
        signer_id = receipt.get('signer_id')
        issued_at = receipt.get('issued_at_utc')
        if not isinstance(signer_id, str) or not isinstance(issued_at, str):
            return False
        resolved = self.resolve(
            signer_id,
            source_kind=expected_source_kind,
            at_utc=issued_at,
        )
        if resolved is None:
            return False
        entry, public_key = resolved
        if entry['fingerprint'] != receipt.get('public_key_sha256'):
            return False
        return verify_receipt(
            receipt,
            content,
            public_key=public_key,
            expected_source_kind=expected_source_kind,
            expected_signer_id=signer_id,
        )
