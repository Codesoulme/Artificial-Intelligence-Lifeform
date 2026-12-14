"""Inspect the structured self-experience packet selected for one query."""

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from spora.value_experience import ValueExperienceStore


def run(args):
    store = ValueExperienceStore(args.journal)
    packet = store.reflection_packet(
        args.query,
        limit=args.limit,
        max_chars=args.max_chars,
        include_recent=args.include_recent,
        evidence_policy=args.evidence_policy,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(packet, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        'records': len(packet['records']),
        'experience_ids': [
            record['experience_id']
            for record in packet['records']
        ],
        'acceptable': [
            record['acceptable']
            for record in packet['records']
        ],
        'retrieval_reasons': [
            record['retrieval_reasons']
            for record in packet['records']
        ],
    }, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--journal', type=Path, required=True)
    parser.add_argument('--query', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=3)
    parser.add_argument('--max-chars', type=int, default=180)
    parser.add_argument('--include-recent', action='store_true')
    parser.add_argument(
        '--evidence-policy',
        choices=('review', 'feedback_only'),
        default='review',
    )
    args = parser.parse_args()
    if args.limit < 1 or args.max_chars < 40:
        parser.error('Reflection limit or size is invalid')
    run(args)
