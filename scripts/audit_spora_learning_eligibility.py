"""Report learning eligibility without exposing journal or feedback text."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import spora_feedback_review as review
from spora.event_ledger import digest

SUFFIXES = dict(generation='.generation.sqlite3', feedback='.explicit.sqlite3', decisions='.review.sqlite3')
ERRORS = (ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError, sqlite3.Error)


def _snapshot(journal, copy=None):
    # Opening even a read-only WAL database may create sidecars. Open SQLite only on private copies.
    files = [journal]
    for suffix in SUFFIXES.values():
        db = journal.with_suffix(suffix)
        files.extend((db, Path(str(db)+'-wal'), Path(str(db)+'-journal')))
    hashes = {}
    for path in files:
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            continue
        if path.name.endswith('-journal') and data:
            raise OSError('Database not quiescent')
        if path.name.endswith('-wal') and data and path.name[:-4] not in hashes:
            raise ValueError('Orphaned WAL')
        hashes[path.name] = digest(data)
        if copy is not None:
            (copy/path.name).write_bytes(data)
    return hashes


def _read(journal, report, tok, pins, public, witness_public_key):
    present = report['present']
    if not present['journal']:
        return 'inconsistent_evidence' if any(present.values()) or pins is not None else 'missing_source'
    data = journal.read_bytes()
    report['runtime'] = review.audit.inventory(data)
    if not present['generation']:
        if pins is not None or present['feedback'] or present['decisions']:
            return 'inconsistent_evidence'
        return 'unverified_source' if data else 'empty_source'
    if present['decisions'] and not present['feedback']:
        return 'inconsistent_evidence'
    if pins is None or public is None:
        return 'missing_independent_pins'
    if (not pins.trace or not isinstance(pins.feedback, str) or not isinstance(pins.decision, str)
            or (pins.decision and not pins.feedback)):
        return 'inconsistent_evidence'
    events = review._events(journal.with_suffix(SUFFIXES['generation']))
    if not events or events[-1]['event_hash'] != pins.trace:
        return 'inconsistent_evidence'
    signed = any(e['kind'] == 'generation.start' and e['payload'].get('witness') is not None for e in events)
    if signed and witness_public_key is None:
        return 'missing_witness_key'
    if tok is None:
        tok = review.audit.tokenizer()
    if not pins.feedback:
        if present['decisions']:
            return 'inconsistent_evidence'
        _, book, records = review.load(journal, tok, trace_head=pins.trace, feedback_head='',
                                       witness_public_key=witness_public_key)
        active, previous, decisions = {}, {}, []
    else:
        service = review.Review(journal, tok, public, witness_public_key=witness_public_key)
        state = service._read(pins)
        book, records, active, previous = state.book, state.records, state.active(), state.previous
        decisions = review._events(service.path) if present['decisions'] else []
    latest = list(book.latest.values())
    authorized = {item['observation'] for item in active.values()}
    # A superseded approval is not an explicit withdrawal. Report both channels independently.
    report['verified'] = dict(
        signed_generation=signed, linked_experiences=len(records), runtime_signals=len(book._runtime_index),
        explicit_events=len(book.index), current_notes=sum(book.current(ref) for ref in latest),
        note_withdrawals=sum(n['action'] == 'withdraw' for n in book.notes.values()),
        decisions=len(decisions), decision_withdrawals=sum(e['payload']['action'] == 'withdraw' for e in decisions),
        inactive_approvals=len(previous)-len(active),
        active_scopes=dict(Counter(item['scope'] for item in active.values())),
        current_without_approval=sum(book.current(ref) and ref not in authorized for ref in latest))
    report['active_permissions'] = len(active)
    if active:
        return 'active_review'
    if previous:
        return 'approval_invalidated'
    if decisions:
        return 'approval_withdrawn'
    if not latest:
        return 'no_explicit_feedback'
    return 'feedback_unapproved' if report['verified']['current_notes'] else 'no_current_feedback'


def inspect(journal, *, tokenizer=None, pins=None, public=None, witness_public_key=None):
    """Inventory only. A successful replay is not authority to run a training job."""
    journal = Path(journal)
    report = dict(format='spora-learning-eligibility-v1', training_authorized=False, active_permissions=None)
    try:
        with TemporaryDirectory() as folder:
            before = _snapshot(journal, Path(folder))
            report['present'] = dict(journal=journal.name in before, **{
                name: journal.with_suffix(suffix).name in before for name, suffix in SUFFIXES.items()})
            try:
                status = _read(Path(folder)/journal.name, report, tokenizer, pins, public, witness_public_key)
            except ERRORS:
                status = 'inconsistent_evidence'
            if _snapshot(journal) != before:
                status = 'source_changed'
    except OSError:
        status = 'source_unavailable'
    except ERRORS:
        status = 'inconsistent_evidence'
    if status in ('source_changed', 'source_unavailable', 'inconsistent_evidence'):
        report.pop('verified', None)
        report.pop('runtime', None)
        report['active_permissions'] = None
    return dict(report, status=status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('journal', type=Path)
    parser.add_argument('--trace-head')
    parser.add_argument('--feedback-head', help='Independently retained feedback head, or new')
    parser.add_argument('--decision-head', help='Independently retained decision fingerprint, or new')
    parser.add_argument('--public-key', help='Independently trusted review public key (hex)')
    parser.add_argument('--witness-public-key', type=Path)
    args = parser.parse_args()
    inputs = (args.trace_head, args.feedback_head, args.decision_head, args.public_key)
    pins = public = None
    if any(v is not None for v in inputs) or args.witness_public_key is not None:
        if not all(inputs):
            parser.error('Supply all three independent heads and the review public key')
        pins = review.Heads(args.trace_head, '' if args.feedback_head == 'new' else args.feedback_head,
                            '' if args.decision_head == 'new' else args.decision_head)
        try:
            public = review.audit.Ed25519PublicKey.from_public_bytes(bytes.fromhex(args.public_key))
        except ValueError:
            parser.error('Invalid review public key')
    report = inspect(args.journal, pins=pins, public=public, witness_public_key=args.witness_public_key)
    print(json.dumps(report, indent=2, sort_keys=True))
    if report['status'] in ('source_changed', 'source_unavailable', 'inconsistent_evidence'):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
