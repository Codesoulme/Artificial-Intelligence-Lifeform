"""Execution-bound, single-use learning permits for isolated SPORA research."""
from __future__ import annotations

import base64
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import secrets

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from .event_ledger import EventLedger, canonical, digest
from .research_feedback_permission import supported
from .research_source_receipt import FORMAT_ED25519, create_ed25519_receipt, verify_receipt
from .working_checkpoint_lock import lock_working_checkpoint


PERMIT_FORMAT = 'spora-execution-bound-learning-permit-v1'
OUTCOME_FORMAT = 'spora-learning-outcome-receipt-v1'
USE_EVENT = 'spora.learning-permit.use.v1'
OUTCOME_EVENT = 'spora.learning-permit.outcome.v1'
TRIAL_PURPOSE = 'synthetic-correction-replay-v1'
GENESIS = 'spora.learning-permit.start.v1'
BINDING_HASHES = ('source_set_sha256', 'trace_head', 'feedback_head', 'decision_head', 'use_head',
                  'parent_checkpoint_sha256', 'candidate_config_sha256')
BINDING_FIELDS = {*BINDING_HASHES, 'purpose', 'policy_version'}
PERMIT_FIELDS = {*BINDING_FIELDS, 'format', 'not_before_utc', 'expires_at_utc', 'nonce'}
OUTCOME_HASHES = ('permit_sha256', 'execution_event_hash', 'actual_source_set_sha256',
                  'candidate_sha256', 'parameter_delta_sha256', 'regression_result_sha256')
OUTCOME_FIELDS = {*OUTCOME_HASHES, 'format', 'status'}
RECEIPT_FIELDS = {'format', 'source_kind', 'content_sha256', 'receipt_id', 'issued_at_utc',
                  'signer_id', 'public_key_sha256', 'signature'}


def _sha(value, name):
    if not isinstance(value, str) or not re.fullmatch(r'[0-9a-f]{64}', value):
        raise ValueError(f'{name} must be 64 lowercase hex characters')
    return value


def _time(value, name):
    if not isinstance(value, str) or not value:
        raise ValueError(f'{name} required')
    try:
        parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    except ValueError as exc:
        raise ValueError(f'invalid {name}') from exc
    if parsed.utcoffset() is None:
        raise ValueError(f'{name} must include timezone')
    return parsed.astimezone(timezone.utc)


def _now(value=None):
    if value is None:
        return datetime.now(timezone.utc)
    if isinstance(value, datetime):
        if value.utcoffset() is None:
            raise ValueError('current time must include timezone')
        return value.astimezone(timezone.utc)
    return _time(value, 'current time')


def _validate_binding(binding):
    if not isinstance(binding, dict) or set(binding) != BINDING_FIELDS:
        raise ValueError('invalid execution binding')
    for name in BINDING_HASHES:
        _sha(binding[name], name)
    for name in ('purpose', 'policy_version'):
        if not isinstance(binding[name], str) or not binding[name].strip():
            raise ValueError(f'{name} required')


def _validate_permit(body):
    if not isinstance(body, dict) or set(body) != PERMIT_FIELDS or body['format'] != PERMIT_FORMAT:
        raise ValueError('invalid permit body')
    _validate_binding({name: body[name] for name in BINDING_FIELDS})
    _sha(body['nonce'], 'nonce')
    start = _time(body['not_before_utc'], 'not_before_utc')
    end = _time(body['expires_at_utc'], 'expires_at_utc')
    if end <= start:
        raise ValueError('permit expiry must be after start')
    return start, end


def build_permit(*, binding, not_before_utc, expires_at_utc):
    _validate_binding(binding)
    body = dict(binding, format=PERMIT_FORMAT, nonce=secrets.token_hex(32),
                not_before_utc=not_before_utc, expires_at_utc=expires_at_utc)
    _validate_permit(body)
    return body


def _sign(body, private_key, signer):
    return {
        'body': dict(body),
        'receipt': create_ed25519_receipt(
            canonical(body), source_kind='document', private_key=private_key,
            signer_id=signer,
        ),
    }


def sign_permit(body, private_key):
    _validate_permit(body)
    return _sign(body, private_key, PERMIT_FORMAT)


def _unpack(envelope):
    if not isinstance(envelope, dict) or set(envelope) != {'body', 'receipt'}:
        raise ValueError('invalid signed envelope')
    return envelope['body'], envelope['receipt']


def _verify_signature(body, receipt, public_key, signer):
    if (not isinstance(receipt, dict) or set(receipt) != RECEIPT_FIELDS
            or not all(isinstance(value, str) for value in receipt.values())
            or receipt['format'] != FORMAT_ED25519 or not isinstance(public_key, Ed25519PublicKey)
            or not verify_receipt(receipt, canonical(body), public_key=public_key,
                                  expected_source_kind='document', expected_signer_id=signer)
            or base64.urlsafe_b64encode(base64.urlsafe_b64decode(receipt['signature'])).decode('ascii')
            != receipt['signature']):
        raise ValueError(f'untrusted signature for {signer}')


def verify_permit(envelope, *, public_key, binding, current_time=None):
    _validate_binding(binding)
    body, receipt = _unpack(envelope)
    start, end = _validate_permit(body)
    _verify_signature(body, receipt, public_key, PERMIT_FORMAT)
    for name, value in binding.items():
        if body[name] != value:
            raise ValueError(f'learning permit does not bind {name}')
    now = _now(current_time)
    if now < start:
        raise ValueError('learning permit is not yet valid')
    if now >= end:
        raise ValueError('learning permit expired')
    return digest(canonical(body).encode('utf-8'))


@contextmanager
def reviewed_binding(review, pins, dependencies, *, use_head, parent_checkpoint_sha256, candidate_config_sha256,
                     purpose, policy_version, trial_inputs=None):
    """Keep cooperating review writers out until the caller finishes admission."""
    if review.witness_public_key is None:
        raise ValueError('signed generation witness required')
    links = tuple(tuple(row) for row in dependencies)
    with review.snapshot(pins) as state:
        if not supported(state.active(), links) or len({row[0] for row in links}) != len(links):
            raise ValueError('inactive or duplicate source')
        binding = dict(use_head=use_head, source_set_sha256=digest(canonical(sorted(links)).encode('utf-8')),
                       trace_head=pins.trace, feedback_head=pins.feedback, decision_head=pins.decision,
                       parent_checkpoint_sha256=parent_checkpoint_sha256,
                       candidate_config_sha256=candidate_config_sha256,
                       purpose=purpose, policy_version=policy_version)
        _validate_binding(binding)
        if trial_inputs is not None:
            trial_inputs.check_sources(state, links, binding)
        yield binding


class PermitUseLedger:
    """Append-only one-time consumption record for cooperating trainers."""

    def __init__(self, path):
        self.path = Path(path).resolve()

    def initialize(self):
        with lock_working_checkpoint(self.path):
            if self.path.exists():
                raise FileExistsError(self.path)
            with EventLedger.create(self.path) as ledger:
                initial = ledger.append(GENESIS, {}, event_id=secrets.token_hex(32), source='research-gateway')
                return initial['event_hash']

    def consume(self, envelope, *, public_key, review, pins, dependencies, job, expected_head, trial_inputs=None):
        """Authorize once against a caller-held current ledger head under a writer lock."""
        _sha(expected_head, 'expected_head')
        envelope = json.loads(canonical(envelope))
        snapshot = reviewed_binding(review, pins, dependencies, use_head=expected_head,
                                    trial_inputs=trial_inputs, **job)
        with lock_working_checkpoint(self.path), snapshot as binding:
            isolated_trial = binding['purpose'] == TRIAL_PURPOSE
            if isolated_trial != (trial_inputs is not None):
                raise ValueError('trial purpose requires its measured inputs')
            if not self.path.is_file():
                raise FileNotFoundError(self.path)
            with EventLedger.open(self.path) as ledger:
                if ledger.verify()['head_hash'] != expected_head:
                    raise ValueError('permit ledger head mismatch')
                events = ledger.events()
                if (events[0]['kind'] != GENESIS or any(e['kind'] != USE_EVENT for e in events[1:])
                        or any(e['source'] != 'research-gateway' for e in events)):
                    raise ValueError('unexpected permit ledger history')
                if len(events) > 1 and (isolated_trial or events[-1]['payload'].get('isolated_trial')):
                    raise ValueError('isolated trial already registered')
                permit = verify_permit(envelope, public_key=public_key, binding=binding)
                nonce = envelope['body']['nonce']
                payload = dict(permit_sha256=permit, source_set_sha256=binding['source_set_sha256'])
                if isolated_trial:
                    payload['isolated_trial'] = True
                result = ledger.append(USE_EVENT, payload, event_id=nonce,
                                       source='research-gateway', idempotency_key='permit:' + nonce)
                if result['duplicate']:
                    raise ValueError('learning permit already consumed')
        return dict(payload, execution_event_hash=result['event_hash'])


def _validate_outcome(body):
    if not isinstance(body, dict) or set(body) != OUTCOME_FIELDS or body['format'] != OUTCOME_FORMAT:
        raise ValueError('invalid outcome body')
    if body['status'] not in ('completed', 'stopped', 'failed'):
        raise ValueError('invalid outcome status')
    for name in OUTCOME_HASHES:
        if name in ('candidate_sha256', 'parameter_delta_sha256', 'regression_result_sha256'):
            if body['status'] != 'completed' and body[name] is None:
                continue
        _sha(body[name], name)


def build_outcome(use, *, actual_source_set_sha256, status, candidate_sha256=None,
                  parameter_delta_sha256=None, regression_result_sha256=None):
    body = dict(format=OUTCOME_FORMAT, permit_sha256=use['permit_sha256'],
                execution_event_hash=use['execution_event_hash'], actual_source_set_sha256=actual_source_set_sha256,
                status=status, candidate_sha256=candidate_sha256, parameter_delta_sha256=parameter_delta_sha256,
                regression_result_sha256=regression_result_sha256)
    _validate_outcome(body)
    return body


def sign_outcome(body, private_key):
    _validate_outcome(body)
    return _sign(body, private_key, OUTCOME_FORMAT)


def verify_outcome(envelope, *, public_key, use, **observed):
    """Compare the signed result with independently observed inputs and artifacts."""
    body, receipt = _unpack(envelope)
    _validate_outcome(body)
    _verify_signature(body, receipt, public_key, OUTCOME_FORMAT)
    if body['actual_source_set_sha256'] != use['source_set_sha256']:
        raise ValueError('outcome sources differ from permit')
    if body != build_outcome(use, **observed):
        raise ValueError('outcome differs from observed execution')
    return dict(body)
