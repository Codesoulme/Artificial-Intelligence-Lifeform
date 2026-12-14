import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from spora.research_bitemporal_repair import RepairBook
from spora.research_revision_ledger import verify_ledger_segments, write_ledger_segment


def day(n):
    return f'2025-01-{n:02d}'


def compare(key, a, b):
    return 'alias' if (a, b) == ('x', 'y') else 'change'


class RepairTests(unittest.TestCase):
    def setUp(self):
        self.book = RepairBook(compare)
        self.key = 'person', 'job'

    def report(self, event, time, received=None, *, value=None, address=None):
        return self.book.submit(event, *(address or self.key), day(received or time),
                                source='user_statement', action='report', effective=day(time), value=value or event)

    def review(self, event, target, basis, when, signal):
        return self.book.submit(event, *self.key, day(when), source='user_confirmation', action='review',
                                target=target, basis=basis, signal=signal)

    def undo(self, event, target, when, action='withdraw'):
        return self.book.submit(event, *self.key, day(when), source='user_undo', action=action, target=target)

    def visible(self, **kwargs):
        return [r.event for r in self.book.history(*self.key, **kwargs)]

    def test_same_day_cutoffs_preserve_each_revision_across_replay(self):
        self.report('start', 1)
        self.report('a', 2, 4)
        self.report('unrelated', 3, 4, address=('other', 'job'))
        self.report('b', 2, 4)
        self.undo('undo', 'b', 4)
        events = self.book.ledger.ledger_events
        pins = [e['event_hash'] for e in events]
        for book in (self.book, RepairBook.replay(events, compare, mode='full')):
            for pin, expected in zip(pins, [None,'a','a','b',None], strict=True):
                row = book.observation(*self.key, on=day(2), through_hash=pin)
                self.assertEqual(row.event if row else None, expected)
                historical = book.history(*self.key, through_hash=pin, known_by=day(3))
                self.assertEqual([d.event for d in historical], ['start'])
            self.assertEqual(book.view('other','job',through_hash=pins[1]), ())
            self.assertEqual(book.observation(*self.key, on=day(2), known_by=day(4)), None)
            self.assertEqual(book.history(*self.key, as_of=day(2))[-1].event, 'start')
            self.assertIsNone(book.observation(*self.key, on=day(3)))
        self.book = book
        self.report('c', 2, 4)
        self.assertEqual(self.visible(through_hash=pins[-1]), ['start'])
        self.assertEqual(self.visible(through_hash=book.ledger.ledger_head_hash), ['start','c'])

    def test_unknown_or_other_branch_receipts_never_fall_back_to_latest(self):
        self.report('a', 1)
        fork = RepairBook.replay(self.book.ledger.ledger_events, compare)
        self.report('b', 2)
        fork.submit('b', *self.key, day(2), source='user_statement', action='report', effective=day(2), value='other')
        for pin in ('', 'b', 1, [], fork.ledger.ledger_head_hash):
            with self.assertRaisesRegex(ValueError, 'receipt'):
                self.book.history(*self.key, through_hash=pin)
        with self.assertRaises(ValueError):
            self.book.observation(*self.key, on='2025-01')

    def test_exact_observation_is_not_a_new_admission(self):
        self.report('x', 1)
        self.report('y', 2)
        pin = self.book.ledger.ledger_head_hash
        self.review('yes','y','x',2,'change')
        active = self.book.ledger.ledger_head_hash
        self.undo('drop','yes',2,action='revoke')
        self.assertEqual(self.book.observation(*self.key, on=day(2), through_hash=pin).signal, 'alias')
        self.assertTrue(self.book.observation(*self.key, on=day(2), through_hash=active).admitted)
        self.assertEqual(self.book.observation(*self.key, on=day(2)).signal, 'uncertain')
        self.assertEqual(self.visible(), ['x'])

    def test_changed_basis_rejudges_only_affected_records(self):
        for mode, expected in [('local', ['a', 'x', 'z', 'end']), ('full', ['a', 'x', 'z', 'end']),
                               ('target_only', ['a', 'x', 'y', 'z', 'end'])]:
            self.book = RepairBook(compare, mode=mode)
            self.report('a', 1)
            self.report('y', 3)
            self.report('z', 4)
            self.report('end', 5)
            before = self.book.comparisons
            self.report('x', 2, 6)
            self.assertEqual(self.visible(), expected)
            self.assertEqual(self.visible(known_by=day(5)), ['a', 'y', 'z', 'end'])
            self.assertEqual(self.visible(as_of=day(2), known_by=day(5)), ['a'])
            self.assertEqual(self.visible(as_of=day(2), known_by=day(6)), ['a', 'x'])
            if mode == 'local':
                self.assertEqual(self.book.comparisons - before, 3)

    def test_late_confirmation_and_revoke_do_not_invent_past_knowledge(self):
        self.report('x', 1)
        self.report('y', 2)
        self.report('z', 3)
        self.review('r', 'y', 'x', 4, 'change')
        self.assertEqual(self.visible(), ['x', 'y', 'z'])
        self.assertEqual(self.visible(known_by=day(3)), ['x', 'z'])
        self.assertEqual(self.book.view(*self.key)[2].basis, 'y')
        self.undo('u', 'r', 5, 'revoke')
        self.assertEqual(self.visible(), ['x', 'z'])
        self.assertEqual(self.book.view(*self.key)[1].signal, 'uncertain')
        self.assertEqual(self.book.view(*self.key)[2].basis, 'x')
        self.assertEqual(self.visible(known_by=day(4)), ['x', 'y', 'z'])
        self.assertFalse(self.review('r', 'y', 'x', 4, 'change'))
        self.assertEqual(self.visible(), ['x', 'z'])

    def test_backfill_cannot_rebind_or_revive_review(self):
        self.report('x', 1)
        self.report('y', 3)
        self.review('r', 'y', 'x', 4, 'change')
        self.report('middle', 2, 5)
        with self.assertRaises(ValueError):
            self.review('late', 'y', 'x', 6, 'change')
        self.undo('drop', 'middle', 7)
        self.assertEqual(self.visible(), ['x'])
        self.assertIsNone(self.book.view(*self.key)[1].review)
        self.review('new', 'y', 'x', 8, 'change')
        self.assertEqual(self.visible(), ['x', 'y'])

    def test_same_day_correction_does_not_revive_superseded_claim(self):
        self.report('a', 1)
        self.report('b', 2)
        self.report('c', 2, 3)
        self.report('d', 2, 3)
        self.assertEqual(self.visible(known_by=day(2)), ['a', 'b'])
        self.assertEqual(self.visible(known_by=day(3)), ['a', 'd'])
        self.undo('undo', 'd', 4)
        self.assertEqual(self.visible(), ['a'])
        with self.assertRaises(ValueError):
            self.review('late', 'b', 'a', 5, 'change')

    def test_other_field_and_subject_keep_views(self):
        for key in [('other', 'job'), ('person', 'home')]:
            self.report(key[0] + key[1], 1, address=key)
        other = self.book.view('other', 'job')
        home = self.book.view('person', 'home')
        self.report('a', 2)
        self.report('b', 3)
        self.review('r', 'b', 'a', 4, 'alias')
        self.assertIs(other, self.book.view('other', 'job'))
        self.assertIs(home, self.book.view('person', 'home'))
        for key in [('other', 'job'), ('person', 'home')]:
            with self.assertRaises(ValueError):
                self.book.submit('wrong', *key, day(5), action='revoke', target='r', source='user_undo')

    def test_invalid_actions_leave_ledger_intact(self):
        self.report('a', 1)
        self.report('b', 2)
        for call in [lambda: self.report('a', 3), lambda: self.report('late', 1), lambda: self.report('future', 5, 4),
                     lambda: self.review('r', 'b', 'a', 3, 'unknown'), lambda: self.undo('drop', 'missing', 3),
                     lambda: self.book.submit('r', *self.key, day(4), action='review', source='model_inference',
                                              target='b', basis='a', signal='change')]:
            with self.assertRaises(ValueError):
                call()
        self.assertEqual(self.book.ledger.ledger_event_count, 2)
        self.assertEqual(self.visible(), ['a', 'b'])

    def test_replay_and_continuation_preserve_source_and_reject_changed_scorer(self):
        self.report('x', 1)
        self.report('y', 2)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            first = write_ledger_segment(root, self.book.ledger.ledger_events)
            events = verify_ledger_segments([first], root)['events']
            with self.assertRaisesRegex(ValueError, 'drift'):
                RepairBook.replay(events, lambda *_: 'change')
            self.book = RepairBook.replay(events, compare)
            self.review('correct', 'y', 'x', 4, 'change')
            second = write_ledger_segment(root, self.book.ledger.ledger_events[2:], start_version=2,
                initial_parent_hash=first['head_hash'], initial_parent_event_id='y')
            restored = RepairBook.replay(verify_ledger_segments([first, second], root)['events'], compare)
            self.assertEqual(restored.view(*self.key), self.book.view(*self.key))
            self.assertEqual(restored.view(*self.key, known_by=day(2))[1].signal, 'alias')

    def test_failed_comparison_does_not_publish_a_partial_update(self):
        self.report('x', 1)
        self.book.scorer = lambda *_: 'invalid'
        with self.assertRaises(ValueError):
            self.report('b', 2)
        self.assertEqual(self.book.ledger.ledger_event_count, 1)
        self.book.scorer = compare
        self.assertTrue(self.report('b', 2))

    def test_revoked_comparison_is_not_a_new_fact_if_its_basis_disappears(self):
        self.report('start', 1)
        self.report('next', 2)
        self.review('r', 'next', 'start', 3, 'change')
        self.undo('revoke', 'r', 4, 'revoke')
        self.undo('withdraw', 'start', 5)
        self.assertEqual(self.visible(), [])
        self.assertEqual(self.book.view(*self.key)[0].signal, 'uncertain')
        self.assertEqual(self.visible(known_by=day(3)), ['start', 'next'])
        with self.assertRaises(ValueError):
            self.review('late', 'next', 'start', 6, 'change')
        self.report('replacement', 2, 7, value='next')
        self.assertEqual(self.visible(), ['replacement'])

    def test_two_segments_replay_in_a_fresh_process_with_full_recomputation(self):
        # Fixed structural control: different values compare as changes unless reviewed.
        self.book = RepairBook(lambda *_: 'change')
        self.key = 'Miren', 'studio'
        self.report('base', 1, value='Atrium')
        self.report('other', 1, address=('Senna', 'studio'), value='Atrium')
        self.report('role', 1, address=('Miren', 'role'), value='Weaver')
        self.report('move', 5, value='Gallery')
        self.review('first', 'move', 'base', 6, 'alias')
        self.report('last', 7, value='Loft')
        with TemporaryDirectory() as directory:
            root = Path(directory)
            first = write_ledger_segment(root, self.book.ledger.ledger_events)
            self.report('insert', 3, 8, value='Terrace')
            self.undo('remove', 'insert', 9)
            self.assertIsNone(self.book.view(*self.key)[1].review)
            self.review('fresh', 'move', 'base', 10, 'change')
            self.report('edit', 5, 11, value='Courtyard')
            self.undo('cancel', 'edit', 12)
            with self.assertRaises(ValueError):
                self.review('stale', 'move', 'base', 13, 'change')
            second = write_ledger_segment(root, self.book.ledger.ledger_events[first['count']:],
                start_version=first['count'], initial_parent_hash=first['head_hash'],
                initial_parent_event_id=first['last_event_id'])
            # Replay checks each local projection digest, including intermediate decisions.
            worker = '''
import json, sys
from spora.research_bitemporal_repair import RepairBook
from spora.research_revision_ledger import verify_ledger_segments
events = verify_ledger_segments(json.load(sys.stdin), sys.argv[1])['events']
book = RepairBook.replay(events, lambda *_: 'change', mode='full')
def ids(*key, **dates):
    return [r.event for r in book.history(*key, **dates)]
key = 'Miren', 'studio'
views = [ids(*key, known_by=f'2025-01-{day:02d}') for day in range(6, 13)]
views.extend([ids(*key, as_of='2025-01-04', known_by='2025-01-08'),
              ids('Senna', 'studio'), ids('Miren', 'role')])
print(json.dumps(views))
'''
            result = subprocess.run([sys.executable, '-X', 'utf8', '-B', '-c', worker, directory],
                cwd=Path(__file__).resolve().parents[1], input=json.dumps([first, second]),
                stdout=subprocess.PIPE, text=True, check=True, timeout=60)
            self.assertEqual(json.loads(result.stdout), [
                ['base'], ['base', 'last'], ['base', 'insert', 'last'], ['base', 'last'],
                ['base', 'move', 'last'], ['base', 'edit', 'last'], ['base', 'last'],
                ['base', 'insert'], ['other'], ['role']])
