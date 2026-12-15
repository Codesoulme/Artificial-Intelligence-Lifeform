"""Offline single-key anchor handoff at a fixed, externally checked checkpoint."""
from hashlib import sha256
import re

from .event_ledger import canonical
from .research_root_trust import resolve_root_key, root_policy_digest, verify_root_policy
from .research_source_receipt import public_key_fingerprint
from .trace_anchor import SIGNER_ID, make_payload, verify_anchor


def anchor_role(version, payload):
    # The role name belongs to the signed policy. Bind consent to this head only.
    digest = sha256(canonical(payload).encode('utf-8')).hexdigest()
    return f'{SIGNER_ID}:{version}:{digest}'


def _single_key(policy):
    if (type(policy['version']) is not int or policy['version'] < 1
            or type(policy['threshold']) is not int or policy['threshold'] != 1
            or len(policy['keys']) != 1):
        raise ValueError('Expected a single anchor key per version')
    role, entry = next(iter(policy['keys'].items()))
    prefix = f"{SIGNER_ID}:{policy['version']}:"
    if not role.startswith(prefix) or not re.fullmatch('[0-9a-f]{64}', role[len(prefix):]):
        raise ValueError('Expected a checkpoint-specific anchor role')
    return resolve_root_key(policy, fingerprint=entry['fingerprint'])[1]


def verify_handoff(previous, successor, *, trusted_policy_sha256, old_anchor, new_anchor,
                   ledger_snapshot, witness_snapshot, witness_public_key, at_utc):
    """Return the next pin; caller supplies trusted snapshots, time and prior policy pin."""
    if not at_utc or root_policy_digest(previous) != trusted_policy_sha256:
        raise ValueError('Missing time or untrusted previous policy')
    old_key = _single_key(previous)
    new_key = _single_key(successor)
    old_fingerprint = public_key_fingerprint(old_key)
    if old_fingerprint == public_key_fingerprint(new_key):
        raise ValueError('Anchor key did not change')
    if successor['version'] != previous['version'] + 1:
        raise ValueError('Expected the next anchor version')
    payload = make_payload(ledger_snapshot, witness_snapshot, witness_public_key)
    if anchor_role(successor['version'], payload) not in successor['keys']:
        raise ValueError('Policy is not bound to this checkpoint')
    verify_root_policy(successor, previous_policy=previous,
                       trusted_fingerprints={old_fingerprint}, at_utc=at_utc)
    for anchor, key in ((old_anchor, old_key), (new_anchor, new_key)):
        verify_anchor(anchor, ledger_snapshot=ledger_snapshot, witness_snapshot=witness_snapshot,
                      witness_public_key=witness_public_key, anchor_public_key=key)
        if canonical(anchor['payload']) != canonical(payload):
            raise ValueError('Checkpoint encoding changed')
    return root_policy_digest(successor)


def verify_report_handoff(report, *, trusted_checkpoint_sha256, witness_public_key, **handoff):
    """Consume the generation verifier's report plus an independently pinned checkpoint."""
    payload = report['anchor_payload']
    if sha256(canonical(payload).encode('utf-8')).hexdigest() != trusted_checkpoint_sha256:
        raise ValueError('Unexpected checkpoint')
    witness = dict(events=payload['witness_events'], head=payload['witness_head'])
    if canonical(make_payload(report, witness, witness_public_key)) != canonical(payload):
        raise ValueError('Inconsistent generation report')
    return verify_handoff(ledger_snapshot=report, witness_snapshot=witness,
                          witness_public_key=witness_public_key, **handoff)
