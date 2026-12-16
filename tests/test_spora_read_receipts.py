import unittest
from copy import deepcopy
from dataclasses import FrozenInstanceError

from scripts import audit_spora_read_receipts as audit
from spora.research_count_status import count_field
from spora.research_derived_projection import CountProjection
from spora.research_receipt_view import ObservationView, ReadReceipt, RepairBook


class ReceiptTests(unittest.TestCase):
    def setUp(self):
        self.book = RepairBook(audit.change)
        self.pins = [ReadReceipt.capture(self.book)]
        for entry in audit.stream('intraday'):
            audit.append(self.book, *entry)
            self.pins.append(ReadReceipt.capture(self.book))
        self.events = self.book.ledger.all_ledger_events()

    def at(self, pos, **kwargs):
        return ObservationView(self.events, audit.change, receipt=self.pins[pos], **kwargs)

    def test_explicit_immutable_receipt(self):
        self.assertEqual(self.pins[0], ReadReceipt(0, ''))
        with self.assertRaises(FrozenInstanceError):
            self.pins[0].count = 1
        for bad in (None, '', self.pins[-1].ledger_head_hash, {}):
            with self.assertRaises(ValueError):
                ObservationView(self.events, audit.change, receipt=bad)
        for count, head in ((False, ''), (-1, ''), (1.0, 'a'*64), (0, 'a'*64),
                            (1, ''), (1, None), (1, 'f'*63), (1, 'A'*64), (1, 'z'*64)):
            with self.assertRaises(ValueError):
                ReadReceipt(count, head)

    def test_does_not_consume_any_suffix(self):
        for pin in self.pins:
            def bounded():
                yield from self.events[:pin.count]
                self.fail('Read past the host receipt')

            restored = pin.restore(bounded(), audit.change)
            self.assertEqual(ReadReceipt.capture(restored), pin)

    def test_reject_short_wrong_branch_and_corrupted_prefix(self):
        branch = self.pins[1].restore(self.events, audit.change)
        audit.append(branch, 'other', audit.trial.EARLY, audit.trial.OTHER, '99')
        damaged = deepcopy(self.events)
        damaged[0]['payload']['request']['value'] = '99'
        for events in (self.events[:1], branch.ledger.all_ledger_events(), damaged):
            with self.assertRaises(ValueError):
                self.pins[2].restore(events, audit.change)
        with self.assertRaises(ValueError):
            ReadReceipt(1, self.pins[2].ledger_head_hash).restore(self.events, audit.change)

    def test_same_day_revisions_and_undo(self):
        for i, value in enumerate((None, '27', '27', '18', None, '46')):
            view = self.at(i)
            row = view.observation('x', 'count', on=audit.trial.FACT,
                                   through_hash=view.ledger.ledger_head_hash)
            self.assertEqual(row.value if row else None, value)
            with self.assertRaisesRegex(ValueError, 'replace'):
                view.observation('x', 'count', on=audit.trial.FACT,
                                 through_hash=self.pins[i-1].ledger_head_hash)

    def test_intersect_all_three_bounds(self):
        def read(view, when=None):
            return view.observation('x', 'count', on=audit.trial.FACT, known_by=when)

        view = self.at(-1, known_by='2026-05-04')
        self.assertEqual(read(view).value, '27')
        self.assertEqual(read(view, audit.trial.LATE).value, '27')
        self.assertIsNone(read(view, audit.trial.OTHER))
        self.assertIsNone(read(self.at(4, known_by=audit.trial.LATE), audit.trial.LATE))
        with self.assertRaises(ValueError):
            read(view, 'not-a-date')

    def test_correct_snapshot_does_not_fix_wrong_intent(self):
        dates = (audit.trial.EARLY, audit.trial.FACT)
        for i, expected in ((0, None), (1, 'initial'), (3, 'revision')):
            view = self.at(i)
            wrong = audit.trial.evidence(view, dates, (1, 1), 1)
            correct = audit.trial.evidence(view, dates, (0, 1), 0)
            self.assertEqual(wrong, (None, expected))
            self.assertEqual(correct, (expected,))

    def test_derived_total_preserves_original_evidence_after_correction(self):
        book = RepairBook(audit.change)
        day = audit.trial.FACT
        sources = {'a': ('east', day), 'b': ('west', day)}

        def total(state):
            plan = CountProjection(state, 'box', sources, {'sum': ('a', '+', 'b')})
            facts, _ = plan.read(through_hash=state.ledger.ledger_head_hash)
            return facts['sum']

        for event, entity, value in [('a', 'east', '4'), ('b', 'west', '3'), ('edit', 'east', '9')]:
            book.submit(event, entity, count_field('box'), day, source='user_statement',
                        action='report', effective=day, value=value)
            if event == 'b':
                pin = ReadReceipt.capture(book)
                original = total(book)
        self.assertEqual(original.quantity, 7)
        self.assertEqual(total(book).quantity, 12)
        self.assertEqual(total(pin.restore(book.ledger.all_ledger_events(), audit.change)), original)
