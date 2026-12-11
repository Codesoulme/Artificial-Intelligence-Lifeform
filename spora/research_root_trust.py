"""Versioned threshold root policies for signer registries."""

import base64
import binascii
from datetime import datetime, timezone
import hashlib

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from .research_source_receipt import canonical_payload, public_key_fingerprint


FORMAT = 'spora-root-policy-v1'


def parse_utc(value):
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError('Root policy timestamps require timezone information')
    return parsed.astimezone(timezone.utc)


def policy_payload(policy):
    return {
        'format': policy['format'],
        'version': policy['version'],
        'previous_sha256': policy['previous_sha256'],
        'threshold': policy['threshold'],
        'keys': policy['keys'],
        'not_before_utc': policy['not_before_utc'],
        'expires_at_utc': policy['expires_at_utc'],
    }


def root_policy_digest(policy):
    return hashlib.sha256(canonical_payload(policy_payload(policy))).hexdigest()


def _public_entry(public_key):
    if not isinstance(public_key, Ed25519PublicKey):
        raise ValueError('Root policy requires Ed25519 public keys')
    return {
        'fingerprint': public_key_fingerprint(public_key),
        'public_key_pem': public_key.public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        ).decode('ascii'),
    }


def create_root_policy(*, version, public_keys, threshold, signing_private_keys,
                       previous_policy=None, not_before_utc, expires_at_utc):
    if type(version) is not int or version < 1:
        raise ValueError('Root policy version must be positive')
    if type(threshold) is not int or not 1 <= threshold <= len(public_keys):
        raise ValueError('Invalid root policy threshold')
    if not public_keys or not isinstance(signing_private_keys, dict):
        raise ValueError('Root policy keys are required')
    previous_sha256 = root_policy_digest(previous_policy) if previous_policy is not None else None
    payload = {
        'format': FORMAT,
        'version': version,
        'previous_sha256': previous_sha256,
        'threshold': threshold,
        'keys': {
            signer_id: _public_entry(public_key)
            for signer_id, public_key in public_keys.items()
        },
        'not_before_utc': not_before_utc,
        'expires_at_utc': expires_at_utc,
    }
    signatures = {}
    for signer_id, private_key in signing_private_keys.items():
        if not isinstance(private_key, Ed25519PrivateKey):
            raise ValueError('Root policy signing keys must be Ed25519')
        signatures[signer_id] = base64.urlsafe_b64encode(
            private_key.sign(canonical_payload(payload))
        ).decode('ascii')
    return {**payload, 'signatures': signatures}


def _policy_public_keys(policy):
    keys = {}
    for signer_id, entry in policy['keys'].items():
        public_key = serialization.load_pem_public_key(entry['public_key_pem'].encode('ascii'))
        if not isinstance(public_key, Ed25519PublicKey):
            raise ValueError('Root policy key is not Ed25519')
        if public_key_fingerprint(public_key) != entry['fingerprint']:
            raise ValueError('Root policy key fingerprint does not match')
        keys[signer_id] = public_key
    return keys


def _verify_signatures(policy, *, keys, threshold):
    payload = canonical_payload(policy_payload(policy))
    valid = 0
    for signer_id, signature in policy.get('signatures', {}).items():
        public_key = keys.get(signer_id)
        if public_key is None:
            continue
        try:
            decoded = base64.urlsafe_b64decode(signature.encode('ascii'))
            public_key.verify(decoded, payload)
        except (InvalidSignature, ValueError, UnicodeError, binascii.Error):
            continue
        valid += 1
    if valid < threshold:
        raise ValueError('Root policy threshold signatures are insufficient')


def verify_root_policy(policy, *, trusted_fingerprints=None, previous_policy=None, at_utc=None):
    if not isinstance(policy, dict) or policy.get('format') != FORMAT:
        raise ValueError('Invalid root policy format')
    try:
        payload = policy_payload(policy)
    except KeyError as error:
        raise ValueError('Root policy is missing required fields') from error
    moment = parse_utc(at_utc or datetime.now(timezone.utc).isoformat())
    if moment < parse_utc(payload['not_before_utc']) or moment > parse_utc(payload['expires_at_utc']):
        raise ValueError('Root policy is outside its validity window')
    keys = _policy_public_keys(payload)
    if previous_policy is None:
        if trusted_fingerprints is None:
            raise ValueError('Initial root policy requires trusted fingerprints')
        actual = {entry['fingerprint'] for entry in payload['keys'].values()}
        if actual != set(trusted_fingerprints):
            raise ValueError('Initial root policy does not match trusted fingerprints')
    else:
        if payload['version'] <= previous_policy['version']:
            raise ValueError('Root policy version must increase')
        if payload['previous_sha256'] != root_policy_digest(previous_policy):
            raise ValueError('Root policy previous hash does not match')
        verify_root_policy(previous_policy, trusted_fingerprints=trusted_fingerprints, at_utc=at_utc)
        previous_keys = _policy_public_keys(previous_policy)
        _verify_signatures(
            policy, keys=previous_keys, threshold=previous_policy['threshold'],
        )
    _verify_signatures(payload | {'signatures': policy['signatures']},
                       keys=keys, threshold=payload['threshold'])
    return True


def resolve_root_key(policy, *, fingerprint):
    for signer_id, entry in policy['keys'].items():
        if entry['fingerprint'] == fingerprint:
            public_key = serialization.load_pem_public_key(entry['public_key_pem'].encode('ascii'))
            if not isinstance(public_key, Ed25519PublicKey):
                raise ValueError('Root policy key is not Ed25519')
            return signer_id, public_key
    raise KeyError('Root key fingerprint is not authorized')
