"""Reconstruct synthetic quantity prompts from historical observations, without a model."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import audit_spora_number_worlds as worlds
from scripts.verify_spora_receipt_history import compare, pinned
from spora import research_daily_counts as counts
from spora.research_bitemporal_repair import RepairBook

receipt = worlds.prior.receipt
audit = worlds.audit
DAYS = receipt.DAYS


def fixture(case):
    item, unit, field, digits, _, alternatives, actual = case
    key = counts.count_field(unit)
    book = RepairBook(receipt.distinct)

    def record(name, column, day, number):
        book.submit(name, item, column, DAYS[1], action='report', source='user_statement',
                    effective=DAYS[day], value=str(number))

    for day, digit in enumerate(digits):
        record('field'+str(day), field or '无名栏', day, digit)
    yesterday, today = alternatives[actual]
    record('today', key, 1, today)
    record('late', key, 0, yesterday)
    record('equal', key, 1, yesterday)
    for target in ('equal', 'late'):
        book.submit('undo-'+target, item, key, DAYS[1], action='withdraw',
                    source='user_undo', target=target)
    return book.ledger.ledger_events


def reconstruct(book, pin, item, unit, field, task):
    # Neither the hidden alternatives nor the reference outcome are available here.
    cells = [book.observation(item, field or '无名栏', on=d, through_hash=pin) for d in DAYS]
    if any(r is None or r.signal == 'uncertain' for r in cells):
        raise ValueError('Missing original record')
    a, b = (r.value for r in cells)
    text = (f'领用单上，昨天领走的{item}的{field}为{a}，今天领走的{item}的{field}为{b}。' if field else
            f'{item}领用单有一栏没有标题和单位，昨天填的是{a}，今天填的是{b}。')
    readings = counts.daily_counts(book, item, unit, DAYS, through_hash=pin)
    facts = [f'{when}领走{r.quantity}{unit}' for when, r in zip(receipt.WHEN, readings, strict=True) if r]
    if facts:
        text += '实际清点记录：'+'，'.join(facts)+'。'
    text += (f'两天合计领走多少{unit}{item}？' if task == 'total' else f'两天领走的{item}数量相差多少{unit}？')
    return text, readings


def evaluate(case, events):
    expected = fixture(case)
    if [(r['event_id'], r['payload']) for r in events] != [(r['event_id'], r['payload']) for r in expected]:
        raise ValueError('Wrong case or event sequence')
    summary = compare(events, receipt.distinct)
    book = RepairBook.replay(events, receipt.distinct)
    item, unit, field, _, task, alternatives, actual = case
    x, y = alternatives[actual]
    texts, _ = worlds.pair(*case)
    states = [(None, None), (None, y), (x, y), (x, x), (x, None), (None, None)]
    sources = [(None, None), (None, 'today'), ('late', 'today'), ('late', 'equal'), ('late', None), (None, None)]
    matched = []
    for event, quantities, ids in zip(events[1:], states, sources, strict=True):
        pin = event['event_hash']
        question, rows = reconstruct(book, pin, item, unit, field, task)
        if (tuple(r.quantity if r else None for r in rows) != quantities or
                tuple(r.event if r else None for r in rows) != ids):
            raise ValueError('Lost count or changed evidence')
        if quantities in ((None, None), (x, y)):
            arm = 'missing' if quantities[0] is None else 'counted'
            if question != texts[arm]:
                raise ValueError('Question drift')
            matched.append(arm)
        elif question in texts.values():
            raise ValueError('Unexpected complete or empty view')
    return dict(**summary, checked=len(states), matched=matched)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('path', type=Path)
    cli.add_argument('--verify', metavar='SHA256')
    args = cli.parse_args()
    binding = dict(synthetic=True, publishable=False, script=audit.sha(Path(__file__)),
                   reader=audit.sha(Path(counts.__file__)), cases=audit.digest(audit.canonical(worlds.CASES).encode()))
    if args.verify:
        obj = pinned(args.path, args.verify)
        if obj['bindings'] != binding:
            raise ValueError('Changed inputs')
        histories = obj['histories']
    else:
        histories = [fixture(case) for case in worlds.CASES]
    results = [evaluate(case, events) for case, events in zip(worlds.CASES, histories, strict=True)]
    if args.verify:
        if results != obj['results']:
            raise ValueError('Changed summary')
    else:
        receipt.readout.short.save(args.path, dict(bindings=binding, histories=histories, results=results))
    print(audit.sha(args.path))
    print({key: sum(row[key] for row in results) for key in ('events', 'reads', 'end_of_day_different', 'checked')})
    print('matched', sum(len(row['matched']) for row in results))


if __name__ == '__main__':
    main()
