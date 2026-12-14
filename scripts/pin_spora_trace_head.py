"""Create an independently signed pin for a witnessed generation ledger head."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from spora.research_source_receipt import load_or_create_ed25519_keypair
from spora.trace_anchor import create_anchor
from scripts.verify_spora_generation_trace import verify


def run(ledger_path, witness_public_path, anchor_private_path, anchor_public_path, output_path,
        *, tokenizer, journal=None, runtime_binding=None):
    if output_path.exists():
        raise FileExistsError(output_path)
    report = verify(ledger_path, tokenizer, witness_public_key=witness_public_path,
                    journal=journal, runtime_binding=runtime_binding)
    anchor_private, _ = load_or_create_ed25519_keypair(anchor_private_path, anchor_public_path)
    payload = report['anchor_payload']
    anchor = create_anchor(payload, anchor_private)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(anchor, ensure_ascii=False, indent=2) + '\n')
    return payload


if __name__ == '__main__':
    from transformers import AutoTokenizer
    from scripts.deepseek_local_baseline import MODEL

    parser = argparse.ArgumentParser()
    parser.add_argument('ledger', type=Path)
    parser.add_argument('--witness-public-key', type=Path, required=True)
    parser.add_argument('--anchor-private-key', type=Path, required=True)
    parser.add_argument('--anchor-public-key', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--journal', type=Path)
    parser.add_argument('--runtime-binding', type=Path)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    print(json.dumps(run(args.ledger, args.witness_public_key, args.anchor_private_key,
                         args.anchor_public_key, args.output, tokenizer=tokenizer,
                         journal=args.journal, runtime_binding=args.runtime_binding)))
