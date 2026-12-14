"""Audit or migrate one structural memory journal."""

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from spora.structural_journal import (
    audit_journal,
    file_sha256,
    journal_path,
    migrate_journal,
)
from spora.working_checkpoint_lock import lock_working_checkpoint


def run(args):
    checkpoint = Path(args.checkpoint)
    journal = (
        journal_path(checkpoint)
        if args.journal is None
        else Path(args.journal)
    )
    base_sha = file_sha256(checkpoint)
    with lock_working_checkpoint(journal):
        before = audit_journal(journal, base_sha)
        result = {
            'phase': 'audit',
            **{
                key: before[key]
                for key in (
                    'event_count',
                    'digest',
                    'schema_versions',
                    'kinds',
                    'legacy_events',
                )
            },
        }
        if args.migrate:
            destination = (
                None if args.output is None else Path(args.output)
            )
            migrated = migrate_journal(
                journal,
                expected_digest=before['digest'],
                base_checkpoint_sha256=base_sha,
                output=destination,
            )
            result['phase'] = 'migrated'
            result['destination'] = str(
                journal if destination is None else destination
            )
            result.update({
                key: migrated[key]
                for key in (
                    'event_count',
                    'digest',
                    'schema_versions',
                    'kinds',
                    'legacy_events',
                )
            })
    print(json.dumps(result, ensure_ascii=False))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--journal', type=Path)
    parser.add_argument('--migrate', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.output is not None and not args.migrate:
        parser.error('--output requires --migrate')
    run(args)
