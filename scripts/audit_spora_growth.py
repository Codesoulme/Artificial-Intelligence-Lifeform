"""Build or verify a read-only unified SPORA growth audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spora.growth_audit import (
    GrowthSource,
    verify_growth_manifest,
    write_growth_manifest,
)
from spora.structural_journal import journal_path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path)
    parser.add_argument('--verify', type=Path)
    parser.add_argument('--revision-state', type=Path)
    parser.add_argument('--structural-checkpoint', type=Path)
    parser.add_argument('--structural-journal', type=Path)
    parser.add_argument('--value-journal', type=Path)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.verify is not None:
        if any(value is not None for value in (
            args.output,
            args.revision_state,
            args.structural_checkpoint,
            args.structural_journal,
            args.value_journal,
        )):
            raise SystemExit('--verify cannot be combined with source arguments')
        result = verify_growth_manifest(args.verify)
        print(json.dumps({
            'manifest': str(args.verify.resolve()),
            'verified': result['verified'],
            'event_count': result['summary']['event_count'],
            'head_hash': result['head_hash'],
        }, ensure_ascii=False, sort_keys=True))
        return
    if args.output is None:
        raise SystemExit('--output is required when building a manifest')
    sources = []
    if args.revision_state is not None:
        sources.append(GrowthSource(
            'revision_state',
            'revision_ledger',
            args.revision_state,
        ))
    if args.structural_checkpoint is not None:
        journal = args.structural_journal or journal_path(args.structural_checkpoint)
        sources.append(GrowthSource(
            'structural_journal',
            'structural_journal',
            journal,
            args.structural_checkpoint,
        ))
    elif args.structural_journal is not None:
        raise SystemExit('--structural-journal requires --structural-checkpoint')
    if args.value_journal is not None:
        sources.append(GrowthSource(
            'value_experience',
            'value_experience',
            args.value_journal,
        ))
    if not sources:
        raise SystemExit('at least one source is required')
    result = write_growth_manifest(args.output, sources)
    print(json.dumps({
        'manifest': str(args.output.resolve()),
        'event_count': result['summary']['event_count'],
        'head_hash': result['head_hash'],
        'sources': result['ordering'],
    }, ensure_ascii=False, sort_keys=True))


if __name__ == '__main__':
    main()
