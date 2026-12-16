import json
import subprocess
import sys
import unittest
from dataclasses import asdict
from pathlib import Path

from spora.research_bitemporal_repair import RepairBook
from spora.research_count_status import count_field
from spora.research_derived_projection import CountProjection


D1, D2, D3 = '2026-02-01', '2026-02-02', '2026-02-03'
SOURCES = {'a': ('east', D1), 'b': ('east', D2), 'c': ('west', D2), 'd': ('target', D2)}
RULES = {'gap': ('d', '-', 'total'), 'total': ('east', '+', 'c'),
         'east': ('a', '+', 'b'), 'independent': ('d', '-', 'c')}


def compare(*_):
    return 'change'


def projection(book):
    return CountProjection(book, 'box', SOURCES, RULES)


def ticket_projection(book):
    sources = {name: (name, '2026-06-07') for name in ('capacity', 'sold', 'refunds')}
    return CountProjection(book, 'ticket', sources, {
        'unsold': ('capacity', '-', 'sold'),
        'retained': ('sold', '-', 'refunds'),
        'via_sales': ('unsold', '+', 'retained'),
        'direct': ('capacity', '-', 'refunds'),
    })


def snapshot(result):
    return {name: asdict(fact) for name, fact in result.items()}


class DerivedTests(unittest.TestCase):
    def setUp(self):
        self.book = RepairBook(compare)
        self.plan = projection(self.book)

    def report(self, event, name, n, received=D2, unit='box'):
        entity, day = SOURCES[name]
        self.book.submit(event, entity, count_field(unit), received, source='user_statement',
                         action='report', effective=day, value=str(n))
        return self.book.ledger.ledger_head_hash

    def read(self, **dates):
        return self.plan.read(through_hash=self.book.ledger.ledger_head_hash, **dates)

    def stream(self):
        self.report('target', 'd', 20)
        self.report('west', 'c', 5)
        self.report('today', 'b', 4)
        self.report('late', 'a', 4, D3)
        self.report('edit', 'a', 7, D3)
        self.report('equal', 'a', 7, D3)
        self.report('other-unit', 'a', 99, D3, unit='bag')
        self.book.submit('undo', 'east', count_field('box'), D3, source='user_undo',
                         action='withdraw', target='equal')
        self.report('zero', 'a', 0, D3)
        return self.book.ledger.ledger_events

    def test_values_lineage_and_locality(self):
        events = self.stream()
        before = json.dumps(events)
        rows = [self.plan.read(through_hash=e['event_hash']) for e in events]
        self.assertEqual([v['gap'].quantity for v, _ in rows],
                         [None, None, None, 7, 4, 4, 4, None, 11])
        self.assertEqual([v['independent'].quantity for v, _ in rows], [None] + [15] * 8)
        for i in (3, 4, 5, 7, 8):
            self.assertEqual(rows[i][1], ('east', 'total', 'gap'))
            self.assertIs(rows[i][0]['independent'], rows[1][0]['independent'])
        self.assertEqual(rows[6][1], ())
        first = [next(e.state for e in v['gap'].evidence if e.name == 'a') for v, _ in rows]
        self.assertEqual([s.report for s in first[3:]], ['late', 'edit', 'equal', 'equal', 'equal', 'zero'])
        self.assertEqual(first[7].status, 'withdrawn')
        self.assertEqual(first[7].withdrawal, 'undo')
        self.assertEqual(first[8].quantity, 0)
        self.assertEqual(self.read(known_by=D2)[0], rows[2][0])
        self.assertEqual(self.plan.read(through_hash=events[3]['event_hash'], known_by=D3)[0], rows[3][0])
        self.assertEqual(json.dumps(events), before)

    def test_review_loss_and_backfill_invalidate_distant_conclusion(self):
        self.book = RepairBook(lambda *_: 'uncertain')
        self.plan = projection(self.book)
        self.report('a', 'a', 3)
        self.report('b', 'b', 6)
        self.report('c', 'c', 4)
        self.report('d', 'd', 9)
        self.assertIsNone(self.read()[0]['gap'].quantity)
        for event in ('confirm', 'again'):
            self.book.submit(event, 'east', count_field('box'), D3, action='review',
                             source='user_confirmation', target='b', basis='a', signal='change')
            gap = self.read()[0]['gap']
            self.assertEqual(gap.quantity, -4)
            self.assertEqual(next(e.review for e in gap.evidence if e.name == 'b'), event)
            if event == 'confirm':
                self.book.submit('revoke', 'east', count_field('box'), D3, action='revoke',
                                 source='user_undo', target=event)
                self.assertIsNone(self.read()[0]['gap'].quantity)
        self.report('replacement', 'a', 3, D3)
        gap = self.read()[0]['gap']
        self.assertIsNone(gap.quantity)
        self.assertEqual(next(e.state.status for e in gap.evidence if e.name == 'b'), 'pending')

    def test_reject_unknown_receipt_cycle_unknown_input_and_failed_read(self):
        pin = self.report('a', 'a', 2)
        old, _ = self.read()
        self.report('bad', 'b', '02')
        with self.assertRaises(ValueError):
            self.read()
        with self.assertRaises(ValueError):
            self.plan.read(through_hash='missing')
        self.assertEqual(self.plan.read(through_hash=pin), (old, ()))
        for rule in [('x', '+', 'a'), ('absent', '+', 'a'), ('b', '*', 'a')]:
            with self.assertRaises(ValueError):
                CountProjection(self.book, 'box', SOURCES, {'x': rule})

    def test_fresh_process_replays_each_isolated_prefix(self):
        self.check_prefixes(self.stream(), self.plan, projection)

    def test_shared_source_cancels_numerically_but_not_as_evidence(self):
        plan = ticket_projection(self.book)
        day, late = '2026-06-07', '2026-06-08'
        field = count_field('ticket')

        def submit(event, entity, value, received=day):
            self.book.submit(event, entity, field, received, source='user_statement',
                             action='report', effective=day, value=str(value))

        submit('limit', 'capacity', 80)
        submit('returned', 'refunds', 4)
        submit('original', 'sold', 51)
        submit('revision', 'sold', 56, late)
        submit('unrelated', 'other-show', 33, late)
        self.book.submit('withdraw', 'sold', field, late, source='user_undo',
                         action='withdraw', target='revision')
        submit('restore', 'sold', 51, late)
        events = self.book.ledger.ledger_events
        rows = [plan.read(through_hash=e['event_hash']) for e in events]
        expected = [
            (29, 47, 76, 'original'), (24, 52, 76, 'revision'),
            (24, 52, 76, 'revision'), (None, None, None, 'revision'),
            (29, 47, 76, 'restore'),
        ]
        affected = ('unsold', 'retained', 'via_sales')
        for i, (unsold, retained, combined, report) in enumerate(expected, 2):
            values, recomputed = rows[i]
            self.assertEqual(tuple(values[k].quantity for k in affected), (unsold, retained, combined))
            self.assertCountEqual(recomputed, () if i == 4 else affected)
            self.assertIs(values['direct'], rows[1][0]['direct'])
            self.assertEqual(values['direct'].quantity, 76)
            proof = values['via_sales'].evidence
            self.assertCountEqual([p.name for p in proof], ['capacity', 'sold', 'refunds'])
            sold = next(p.state for p in proof if p.name == 'sold')
            self.assertEqual(sold.report, report)
            self.assertEqual(sold.withdrawal, 'withdraw' if i == 5 else None)
        self.assertEqual(plan.read(through_hash=events[-1]['event_hash'], known_by=day)[0], rows[2][0])
        self.check_prefixes(events, plan, ticket_projection)

    def check_prefixes(self, events, plan, factory):
        worker = '''
import json, sys
from tests.test_spora_derived_projection import RepairBook, compare, projection, ticket_projection, snapshot
factory = {'projection': projection, 'ticket_projection': ticket_projection}[sys.argv[1]]
events = json.load(sys.stdin)
rows = []
for i, e in enumerate(events, 1):
    book = RepairBook.replay(events[:i], compare, mode='full')
    result, _ = factory(book).read(through_hash=e['event_hash'])
    rows.append(snapshot(result))
print(json.dumps(rows))
'''
        check = subprocess.run([sys.executable, '-B', '-c', worker, factory.__name__], input=json.dumps(events),
                               cwd=Path(__file__).resolve().parents[1], text=True,
                               stdout=subprocess.PIPE, check=True, timeout=60)
        expected = json.loads(check.stdout)
        for i in (*range(len(events)), *reversed(range(len(events)))):
            state, _ = plan.read(through_hash=events[i]['event_hash'])
            self.assertEqual(json.loads(json.dumps(snapshot(state))), expected[i])
