"""Audit supplied synthetic corrections against archived errors; no model updates."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

from spora import research_roster_corrections as review
from spora.research_bitemporal_repair import RepairBook
from spora.research_roster_projection import ROSTER, roster_value


PIN = '29135144b99a88c83994d25ba8e592162788baf2dd7a469cfbf5523e6b0fbc6f'
ROOT = Path(__file__).resolve().parents[1]/'runs/research/spora-roster-references-v1-20261216'
DAY, FEEDBACK, LATE = '2026-05-01', '2026-05-02', '2026-05-03'


def change(*_):
    return 'change'


def pinned(path, pin):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError('Changed source')
    return json.loads(raw)


def errors():
    result = pinned(ROOT/'result.json', PIN)
    plan = pinned(ROOT/'plan.json', result['plan'])
    for i, (r, output) in enumerate(zip(plan['rows'], result['output'], strict=True)):
        if r['gold'] != output['pred']['candidate']:
            yield i, r, output['paths']['candidate']


def build(row):
    book = RepairBook(change)
    names, task = row['names'], row['task']
    field = review.source_field(task)

    def report(event, key, value, observed=DAY, scope='stage'):
        book.submit(event, scope, key, observed, effective=DAY, value=value,
                    action='report', source='user_statement')

    def source():
        return review.source_at(book, 'stage', task, DAY, through_hash=book.ledger.ledger_head_hash)

    report('roster', ROSTER, roster_value(names))
    report('source', field, row['record'])
    report('independent', field, row['record'], scope='elsewhere')
    # Supervision is supplied from the synthetic label. Only the original source receives it.
    slot = int(row['gold'][-1])
    edit = dict(position=slot+1) if row['gold'].startswith('pos') else dict(person=names[slot])
    pin = review.correct(book, source(), 'fix', FEEDBACK, through_hash=book.ledger.ledger_head_hash, **edit)
    pin = review.withdraw(book, source(), 'undo', FEEDBACK, through_hash=pin, target='fix')
    review.correct(book, source(), 'renew', FEEDBACK, through_hash=pin, **edit)
    report('order', ROSTER, roster_value(names[::-1]), LATE)
    report('repeat', field, row['record'], LATE)
    book.submit('cancel', 'stage', field, LATE, action='withdraw', source='user_undo', target='repeat')
    return book


def verify(row, events):
    if len(events) != 9:
        raise ValueError('Missing events')
    task = row['task']
    who = row['names'][int(row['gold'][-1])]
    explicit = row['gold'].startswith('name')
    ready = 'direct' if explicit else 'resolved'
    statuses = [None, 'no_assignment', 'no_assignment', ready, 'no_assignment', ready,
                'direct' if explicit else 'revision_mismatch', 'no_assignment', None]
    book = RepairBook.replay(events, change)
    for n, (e, status) in enumerate(zip(events, statuses, strict=True), 1):
        pin = e['event_hash']
        prefix = RepairBook.replay(events[:n], change, mode='full')
        for scope in ('stage', 'elsewhere'):
            value = review.correction_at(book, scope, task, DAY, through_hash=pin)
            if value != review.correction_at(prefix, scope, task, DAY, through_hash=pin):
                raise ValueError('Prefix replay drift')
            current = status if scope == 'stage' else ('no_assignment' if n >= 3 else None)
            if ((value.status if value else None) != current or
                    (value.person if value else None) != (who if current == ready else None)):
                raise ValueError('Unexpected projection')
    # After cancellation, the old decision is still available as it was known on day two.
    historic = review.correction_at(book, 'stage', task, DAY, through_hash=events[-1]['event_hash'],
                                    known_by=FEEDBACK)
    if historic.person != who or historic.assignment != 'renew':
        raise ValueError('Lost historical correction')
    return asdict(historic)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('output', type=Path)
    cli.add_argument('--verify')
    args = cli.parse_args()
    rows = list(errors())
    if len(rows) != 12:
        raise ValueError('Unexpected error count')
    if args.verify:
        events = pinned(args.output, args.verify)
    else:
        events = [build(row).ledger.ledger_events for _,row,_ in rows]
    checks = [verify(row, history) for (_,row,_),history in zip(rows, events, strict=True)]
    if not args.verify:
        with args.output.open('x', encoding='utf-8') as stream:
            json.dump(events, stream, ensure_ascii=False, indent=2)
    print(sha256(args.output.read_bytes()).hexdigest(), 'rows', len(checks),
          'initially right', sum(history[0] == answer['person']
                                 for (_,_,history),answer in zip(rows, checks, strict=True)),
          'direct', sum(c['status']=='direct' for c in checks))


if __name__ == '__main__':
    main()
