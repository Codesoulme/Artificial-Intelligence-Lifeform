"""Check a public rotation bundle against a ledger and two separately held pins."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from scripts.verify_spora_generation_trace import verify
from spora.event_ledger import EventLedger, canonical, digest
from spora.research_trace_anchor_rotation import verify_report_handoff
from spora.trace_anchor import load_public_key


def check(ledger, bundle, *, tokenizer, witness_public_key, trusted_policy_sha256,
          trusted_checkpoint_sha256, journal=None, runtime_binding=None, at_utc=None,
          previous_ledger_events=None):
    moment = at_utc or datetime.now(timezone.utc).isoformat()
    document = json.loads(bundle.read_bytes())
    if not isinstance(document, dict) or set(document) != {
            'previous', 'successor', 'old_anchor', 'new_anchor'}:
        raise ValueError('Expected only public policies and anchors')
    report = verify(ledger, tokenizer, witness_public_key=witness_public_key,
                    journal=journal, runtime_binding=runtime_binding)
    extension = {}
    if previous_ledger_events is not None:
        # Bind the second read to the source-pinned replay verifier's exact snapshot.
        with EventLedger.open(ledger) as log:
            log.connection.execute('BEGIN')
            chain = log.verify()
            rows = log.events()
        if any(report[k] != v for k, v in chain.items()):
            raise ValueError('Ledger changed during verification')
        extension = dict(verified_events=rows, previous_ledger_events=previous_ledger_events)
    pin = verify_report_handoff(
        report, **document, **extension, witness_public_key=load_public_key(witness_public_key),
        trusted_policy_sha256=trusted_policy_sha256,
        trusted_checkpoint_sha256=trusted_checkpoint_sha256, at_utc=moment)
    return dict(status='verified_pending_external_pin', version=document['successor']['version'],
                next_policy_sha256=pin, checkpoint_sha256=digest(canonical(report['anchor_payload']).encode()),
                events=report['events'], faithfulness=report['faithfulness'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ledger', type=Path)
    parser.add_argument('bundle', type=Path)
    parser.add_argument('--witness-public-key', type=Path, required=True)
    parser.add_argument('--trusted-policy-sha256', required=True)
    parser.add_argument('--trusted-checkpoint-sha256', required=True)
    parser.add_argument('--previous-ledger-events', type=int,
                        help='Advance from this prefix during rotation. Omit for a fixed checkpoint.')
    parser.add_argument('--journal', type=Path)
    parser.add_argument('--runtime-binding', type=Path)
    args = parser.parse_args()
    from transformers import AutoTokenizer
    from scripts.deepseek_local_baseline import MODEL

    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    print(json.dumps(check(**vars(args), tokenizer=tokenizer), indent=2))
