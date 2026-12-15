"""Check a public rotation bundle against a ledger and two separately held pins."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from scripts.verify_spora_generation_trace import verify
from spora.research_trace_anchor_rotation import verify_report_handoff
from spora.trace_anchor import load_public_key


def check(ledger, bundle, *, tokenizer, witness_public_key, trusted_policy_sha256,
          trusted_checkpoint_sha256, journal=None, runtime_binding=None, at_utc=None):
    moment = at_utc or datetime.now(timezone.utc).isoformat()
    document = json.loads(bundle.read_bytes())
    if not isinstance(document, dict) or set(document) != {
            'previous', 'successor', 'old_anchor', 'new_anchor'}:
        raise ValueError('Expected only public policies and anchors')
    report = verify(ledger, tokenizer, witness_public_key=witness_public_key,
                    journal=journal, runtime_binding=runtime_binding)
    pin = verify_report_handoff(
        report, **document, witness_public_key=load_public_key(witness_public_key),
        trusted_policy_sha256=trusted_policy_sha256,
        trusted_checkpoint_sha256=trusted_checkpoint_sha256, at_utc=moment)
    return dict(status='verified_pending_external_pin', version=document['successor']['version'],
                next_policy_sha256=pin, checkpoint_sha256=trusted_checkpoint_sha256,
                events=report['events'], faithfulness=report['faithfulness'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ledger', type=Path)
    parser.add_argument('bundle', type=Path)
    parser.add_argument('--witness-public-key', type=Path, required=True)
    parser.add_argument('--trusted-policy-sha256', required=True)
    parser.add_argument('--trusted-checkpoint-sha256', required=True)
    parser.add_argument('--journal', type=Path)
    parser.add_argument('--runtime-binding', type=Path)
    args = parser.parse_args()
    from transformers import AutoTokenizer
    from scripts.deepseek_local_baseline import MODEL

    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    print(json.dumps(check(**vars(args), tokenizer=tokenizer), indent=2))
