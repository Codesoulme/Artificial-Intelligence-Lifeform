import unittest

from scripts import audit_spora_count_receipts as receipts
from scripts.audit_spora_number_worlds import CASES, pair
from spora.research_bitemporal_repair import RepairBook
from spora.research_daily_counts import DailyCount, count_field, daily_counts


DAYS = ('2026-01-30', '2026-01-31')
RECEIVED = '2026-02-01'


def different(*_):
    return 'change'


def report(book, event, item, field, index, value):
    book.submit(event, item, field, RECEIVED, effective=DAYS[index], value=str(value),
                action='report', source='user_statement')
    return book.ledger.ledger_head_hash


class DailyCountTests(unittest.TestCase):
    def test_reconstruction_is_bound_to_the_case_and_exact_receipt(self):
        case = CASES[0]
        events = receipts.fixture(case)
        result = receipts.evaluate(case, events)
        self.assertEqual(result['matched'], ['missing', 'counted', 'missing'])
        self.assertEqual(result['checked'], 6)
        for wrong in (events[:-1], receipts.fixture(CASES[1]), events[::-1]):
            with self.assertRaisesRegex(ValueError, 'Wrong case'):
                receipts.evaluate(case, wrong)
        restored = RepairBook.replay(events, different)
        with self.assertRaisesRegex(ValueError, 'Missing original'):
            receipts.reconstruct(restored, events[0]['event_hash'], *case[:3], case[4])
        text, rows = receipts.reconstruct(restored, events[2]['event_hash'], *case[:3], case[4])
        self.assertIsNone(rows[0])
        self.assertIn('实际清点记录：今天领走5幅。', text)
        self.assertNotIn('昨天领走3幅', text)

    def test_equal_observations_are_not_one_state_transition(self):
        book = RepairBook(different)
        field = count_field('块')
        first = report(book, 'today', '地垫', field, 1, 4)
        both = report(book, 'yesterday', '地垫', field, 0, 4)
        changed = report(book, 'corrected', '地垫', field, 1, 0)
        book.submit('undo', '地垫', field, RECEIVED, action='withdraw', source='user_undo', target='corrected')
        final = book.ledger.ledger_head_hash
        old, new = DailyCount(DAYS[0], 'yesterday', 4), DailyCount(DAYS[1], 'today', 4)
        for source in (book, RepairBook.replay(book.ledger.ledger_events, different, mode='full')):
            def read(pin, **kwargs):
                return daily_counts(source, '地垫', '块', DAYS, through_hash=pin, **kwargs)
            self.assertEqual(read(first), (None, new))
            self.assertEqual(read(both), (old, new))
            self.assertEqual(read(both, known_by=DAYS[1]), (None, None))
            self.assertEqual(read(changed), (old, DailyCount(DAYS[1], 'corrected', 0)))
            self.assertEqual(read(final), (old, None))
            self.assertEqual(len(source.history('地垫', field, through_hash=both)), 1)
            self.assertEqual(daily_counts(source, '地垫', '件', DAYS, through_hash=both), (None, None))
            self.assertEqual(daily_counts(source, '窗帘', '块', DAYS, through_hash=both), (None, None))

    def test_identical_and_semantic_aliases_are_different(self):
        for verdict in ('alias', 'uncertain'):
            book = RepairBook(lambda *_: verdict)
            report(book, 'a', '地垫', count_field('块'), 0, 4)
            pin = report(book, 'b', '地垫', count_field('块'), 1, 6)
            self.assertIsNone(daily_counts(book, '地垫', '块', DAYS, through_hash=pin)[1])

    def test_dates_units_and_reports_are_strict(self):
        book = RepairBook(different)
        for n, text in enumerate(['04', '4块', '-1', ' 1', '8.0', '３']):
            pin = report(book, str(n), '地垫', count_field('块'), 0, text)
            with self.assertRaisesRegex(ValueError, 'canonical'):
                daily_counts(book, '地垫', '块', DAYS, through_hash=pin)
        for days, unit, receipt in [((), '块', pin), (DAYS*2, '块', pin), (DAYS, '', pin),
                                    (DAYS, '块', None), (DAYS, '块', 'unseen')]:
            with self.assertRaises(ValueError):
                daily_counts(book, '地垫', unit, days, through_hash=receipt)

    def test_all_worlds_use_only_visible_count_events(self):
        book = RepairBook(different)
        for case in CASES:
            item, unit, field, digits, task, worlds, actual = case
            for day, digit in enumerate(digits):
                pin = report(book, item+'record'+str(day), item, field or '无名栏', day, digit)
            self.assertEqual(daily_counts(book, item, unit, DAYS, through_hash=pin), (None, None))
            for day, count in enumerate(worlds[actual]):
                pin = report(book, item+'count'+str(day), item, count_field(unit), day, count)
            a, b = daily_counts(book, item, unit, DAYS, through_hash=pin)
            self.assertEqual((a.quantity, b.quantity), worlds[actual])
            observed = a.quantity+b.quantity if task == 'total' else abs(a.quantity-b.quantity)
            self.assertEqual(observed, pair(*case)[1]['counted'])
