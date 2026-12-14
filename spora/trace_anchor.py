"""Independent signed anchors for witnessed generation ledger heads."""
from __future__ import annotations

import json
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from spora.event_ledger import canonical
from spora.research_source_receipt import (
    create_ed25519_receipt,
    public_key_fingerprint,
    verify_receipt,
)


FORMAT = 'spora-trace-anchor-v1'
SIGNER_ID = 'spora-trace-anchor-v1'


def make_payload(ledger_snapshot, witness_snapshot, witness_public_key):
    return {
        'format': FORMAT,
        'ledger_events': ledger_snapshot['events'],
        'ledger_head': ledger_snapshot['head_hash'],
        'witness_events': witness_snapshot['events'],
        'witness_head': witness_snapshot['head'],
        'witness_public_key_fingerprint': public_key_fingerprint(witness_public_key),
    }


def create_anchor(payload, private_key):
    if payload.get('format') != FORMAT:
        raise ValueError('Invalid trace anchor payload')
    if public_key_fingerprint(private_key.public_key()) == payload['witness_public_key_fingerprint']:
        raise ValueError('Trace anchor and witness require different keys')
    receipt = create_ed25519_receipt(
        canonical(payload),
        source_kind='model_inference',
        private_key=private_key,
        signer_id=SIGNER_ID,
    )
    return {'format': FORMAT, 'payload': payload, 'receipt': receipt}


def verify_anchor(anchor, *, ledger_snapshot, witness_snapshot, witness_public_key,
                  anchor_public_key):
    if not isinstance(anchor, dict) or anchor.get('format') != FORMAT:
        raise ValueError('Invalid trace anchor')
    payload = anchor.get('payload')
    receipt = anchor.get('receipt')
    if not isinstance(payload, dict) or not isinstance(receipt, dict):
        raise ValueError('Trace anchor is incomplete')
    if public_key_fingerprint(anchor_public_key) == public_key_fingerprint(witness_public_key):
        raise ValueError('Trace anchor and witness require different keys')
    if not verify_receipt(
            receipt, canonical(payload), public_key=anchor_public_key,
            expected_source_kind='model_inference', expected_signer_id=SIGNER_ID):
        raise ValueError('Invalid trace anchor signature')
    expected = make_payload(ledger_snapshot, witness_snapshot, witness_public_key)
    if payload != expected:
        raise ValueError('Trace anchor does not match the current heads')
    return payload


def load_public_key(path: Path) -> Ed25519PublicKey:
    from cryptography.hazmat.primitives import serialization

    raw = Path(path).read_bytes()
    try:
        key = serialization.load_pem_public_key(raw)
    except ValueError:
        payload = json.loads(raw.decode('utf-8'))
        key = Ed25519PublicKey.from_public_bytes(bytes.fromhex(payload['public_key']))
    if not isinstance(key, Ed25519PublicKey):
        raise ValueError('Trace anchor key is not Ed25519')
    return key


def load_anchor(path: Path) -> dict:
    payload = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(payload, dict) or payload.get('format') != FORMAT:
        raise ValueError('Invalid trace anchor')
    return payload
