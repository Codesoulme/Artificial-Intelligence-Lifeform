"""Local, turn-specific feedback. Never sends feedback to the model or grants permission by itself."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import audit_spora_feedback_permission as audit
from spora.event_ledger import EventLedger, digest
from spora.generation_trace import value_witness
from spora.research_explicit_feedback import Feedback, Target


def load(journal, tok, *, trace_head=None, feedback_head=None, witness_public_key=None):
    snapshot, runtime = audit.verified_index(journal, tok, expected_head=trace_head,
                                             witness_public_key=witness_public_key)
    data = journal.read_bytes()
    path = journal.with_suffix('.generation.sqlite3')
    with EventLedger(path, sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True)) as ledger:
        ledger.connection.execute('BEGIN')
        chain = ledger.verify()
        events = ledger.events()
    if digest(data) != snapshot['journal_sha256'] or any(snapshot[k] != v for k, v in chain.items()):
        raise ValueError('Conversation changed during verification')
    witnesses = [e for e in events if e['kind'] == 'value.witness']
    rows = [json.loads(line) for line in data.splitlines()]
    first = snapshot.get('unwitnessed_prefix', len(rows))
    targets, records = {}, {}
    for row, witness in zip(rows[first:], witnesses, strict=True):
        if row['kind'] != 'value_experience':
            continue
        ref = row['generation_event_hash']
        targets[ref] = Target(row['id'], ref, value_witness(row)['sha256'], witness['event_hash'])
        records[ref] = row
    notes = Feedback(journal.with_suffix('.explicit.sqlite3'), targets, runtime, expected_head=feedback_head)
    return snapshot['head_hash'], notes, records


def listing(notes, records, *, show=None):
    if show is not None and show not in records:
        raise ValueError('Unknown generation')
    result = []
    for ref, row in records.items():
        if show is not None and ref != show:
            continue
        current = {}
        for (generation, scope), pin in notes.latest.items():
            if generation != ref:
                continue
            note = notes.notes[pin]
            item = dict(note=pin, action=note['action'], outcome=note['outcome'],
                        reviewable=notes.current(pin))
            if show is not None:
                item['text'] = note['text']
            current[scope] = item
        item = dict(generation=ref, observed_at=row['observed_at'], notes=current)
        if show is not None:
            item.update(question=row['user_input'], answer=row['answer'])
        result.append(item)
    return result


def run(args, tok, stdin):
    text = stdin.read().rstrip('\r\n') if args.command == 'note' else None
    trace, notes, records = load(args.journal, tok, trace_head=getattr(args, 'trace_head', None),
                                  feedback_head=getattr(args, 'feedback_head', None),
                                  witness_public_key=getattr(args, 'witness_public_key', None))
    if args.command in ('list', 'show'):
        result = dict(turns=listing(notes, records, show=getattr(args, 'generation', None)))
    elif args.command in ('note', 'withdraw'):
        previous = None if args.previous == 'new' else args.previous
        pin, duplicate = notes.submit(args.generation, args.scope, previous=previous, text=text,
                                      outcome=getattr(args, 'outcome', None), action=args.command)
        result = dict(note=pin, duplicate=duplicate, current=notes.latest[args.generation, args.scope] == pin)
    elif args.command == 'review':
        evidence = notes.index.get(args.note)
        if not evidence or not notes.current(args.note):
            raise ValueError('Not a current reviewable note')
        result = dict(unsigned_evidence=asdict(evidence))
    else:
        public = audit.Ed25519PublicKey.from_public_bytes(bytes.fromhex(args.public_key))
        decisions = json.loads(args.decisions.read_bytes())
        active = notes.permissions(decisions, trusted_key=public, expected_head=args.decision_head)
        result = dict(eligible=len(active))
    return dict(trace_head=trace, feedback_head=notes.head, **result)


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('journal', type=Path)
    cli.add_argument('--witness-public-key', type=Path, help='Trusted generation witness public record')
    commands = cli.add_subparsers(dest='command', required=True)
    commands.add_parser('list', help='Only witnessed turn references, times and latest note status')
    commands.add_parser('show', help='Locally display a question, answer and latest notes').add_argument('generation')
    for command in ('note', 'withdraw'):
        cmd = commands.add_parser(command, help='Note text is read from stdin' if command == 'note' else 'Withdraw a note')
        cmd.add_argument('generation')
        cmd.add_argument('scope', choices=tuple(audit.permission.SCOPE))
        cmd.add_argument('--previous', required=True, help='Latest note hash for this scope, or new for the first note')
        cmd.add_argument('--trace-head', required=True)
        if command == 'note':
            cmd.add_argument('--outcome', choices=('success', 'failure', 'mixed', 'unknown'))
    review = commands.add_parser('review', help='Inspect unsigned evidence for independent review')
    review.add_argument('note')
    verify = commands.add_parser('verify', help='Replay external decisions, no publication or training')
    for cmd in (review, verify):
        cmd.add_argument('--trace-head', required=True)
        cmd.add_argument('--feedback-head', required=True)
    verify.add_argument('--decisions', type=Path, required=True)
    verify.add_argument('--public-key', required=True)
    verify.add_argument('--decision-head', required=True)
    return cli


if __name__ == '__main__':
    cli = parser()
    args = cli.parse_args()
    if not args.journal.with_suffix('.generation.sqlite3').is_file():
        cli.error('No generation ledger; legacy conversations cannot be targeted')
    try:
        print(json.dumps(run(args, audit.tokenizer(), sys.stdin), ensure_ascii=False))
    except (ValueError, OSError, sqlite3.Error) as exc:
        cli.error(str(exc))
