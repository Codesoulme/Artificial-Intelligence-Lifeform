"""Read-only feedback inventory and offline replay of externally pinned isolated permissions."""
import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.verify_spora_generation_trace import verified_snapshot
from spora.event_ledger import EventLedger, digest
from spora import research_feedback_permission as permission
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey


def copy_ledger(source, destination):
    if destination.exists():
        raise FileExistsError(destination)
    with closing(sqlite3.connect(source.resolve().as_uri()+'?mode=ro', uri=True)) as src:
        with closing(sqlite3.connect(destination)) as dst:
            src.backup(dst)


def inventory(data):
    if data and not data.endswith(b'\n'):
        raise ValueError('Incomplete journal')
    rows = [json.loads(line) for line in data.splitlines()]
    counts = Counter(r['kind'] for r in rows)
    return dict(experiences=counts['value_experience'], feedback=counts['value_feedback'],
                outcomes=counts['value_outcome'], choices=counts['candidate_choice'],
                missing_generation=sum(r['kind'] == 'value_experience' and not r.get('generation_event_hash')
                                       for r in rows))


def verified_index(journal, tokenizer, *, expected_head=None, witness_public_key=None):
    trace = journal.with_suffix('.generation.sqlite3')
    # The existing verifier opens SQLite in WAL mode. Let it operate on a private copy.
    data = journal.read_bytes()
    with TemporaryDirectory() as temp:
        db, log = Path(temp)/'trace.sqlite3', Path(temp)/'journal.jsonl'
        copy_ledger(trace, db)
        log.write_bytes(data)
        report, _ = verified_snapshot(db, tokenizer, journal=log, expected_head=expected_head,
                                      witness_public_key=witness_public_key)
        with EventLedger.open(db) as ledger:
            events = ledger.events()
    snapshot = report['snapshot']
    if journal.read_bytes() != data:
        raise ValueError('Journal changed during audit')
    return snapshot, permission.evidence_index(data, snapshot, events)


def audit(journal, tokenizer=None, *, decisions=None, trusted_key=None, expected_head=None, decision_head=None):
    data = journal.read_bytes()
    report = inventory(data)
    if decisions is not None and not (trusted_key and expected_head and decision_head is not None):
        raise ValueError('Permission replay requires independent pins')
    if not journal.with_suffix('.generation.sqlite3').is_file():
        if decisions is not None or expected_head is not None:
            raise ValueError('Missing generation ledger')
        return dict(report, status='unverified_journal', witnessed=0, reviewable=0, permitted=0)
    snapshot, index = verified_index(journal, tokenizer, expected_head=expected_head)
    if digest(data) != snapshot['journal_sha256']:
        raise ValueError('Journal changed before reporting')
    active = {} if decisions is None else permission.replay(index, decisions, trusted_key=trusted_key,
                                                            expected_head=decision_head)
    return dict(report, status='isolated_replay' if decisions is not None else 'inventory_only',
                witnessed=len(index), reviewable=sum(r.reviewable for r in index.values()), permitted=len(active),
                scopes=dict(Counter(r['scope'] for r in active.values())))


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(ROOT/'runs/open-base-deepseek-r1-1.5b-ad9f0ae',
                                         local_files_only=True, trust_remote_code=False)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('journal', type=Path)
    cli.add_argument('--decisions', type=Path)
    cli.add_argument('--public-key', help='Separately trusted Ed25519 public key, hex')
    cli.add_argument('--decision-head')
    cli.add_argument('--trace-head')
    args = cli.parse_args()
    flags = [v is not None for v in (args.decisions, args.public_key, args.decision_head, args.trace_head)]
    if any(flags) and not all(flags):
        cli.error('Supply all four replay arguments or none for inventory')
    key = Ed25519PublicKey.from_public_bytes(bytes.fromhex(args.public_key)) if args.public_key else None
    entries = json.loads(args.decisions.read_bytes()) if args.decisions else None
    if args.decisions and not isinstance(entries, list):
        cli.error('Expected a decision list')
    tok = tokenizer() if args.journal.with_suffix('.generation.sqlite3').is_file() else None
    print(json.dumps(audit(args.journal, tok, decisions=entries, trusted_key=key,
                           expected_head=args.trace_head, decision_head=args.decision_head)))


if __name__ == '__main__':
    main()
