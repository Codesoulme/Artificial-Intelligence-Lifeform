import unittest

from scripts import audit_spora_ui_receipt_budget as trial
from scripts.score_spora_ui_receipt_budget import check_batch, partial_metrics


class ReceiptBudgetTests(unittest.TestCase):
    def setUp(self):
        self.old = [[1, 2]] + [[1]*512 for _ in range(7)]
        self.new = [[1, 2], [1]*512+[2]] + [[1]*1024 for _ in range(6)]
        self.meta = [dict(ended=i == 0) for i in range(8)]
        self.labels = ['N00'] + ['---']*7
        self.revised = ['N00', 'U10'] + ['---']*6

    def compare(self, prefill='same'):
        return trial.compare(dict(prefill='same', sequences=self.old),
                             dict(prefill=prefill, sequences=self.new), 2)

    def independently_check(self):
        return check_batch(self.old, self.new, self.meta, self.labels, self.revised)

    def test_counts_only_the_continuation(self):
        self.assertEqual(self.compare(), dict(newly_ended=1, extra_tokens=3073))
        self.assertEqual(self.independently_check(), (3073, 1))

    def test_limit_is_scoped_even_on_failure(self):
        with self.assertRaisesRegex(RuntimeError, 'interrupted'):
            with trial.extended():
                self.assertEqual(trial.study.worlds.context.LIMIT, 1024)
                raise RuntimeError('interrupted')
        self.assertEqual(trial.study.context.LIMIT, 512)

    def test_changed_token_or_continued_completion(self):
        self.new[1][511] = 0
        for check in (self.compare, self.independently_check):
            with self.assertRaises(ValueError):
                check()
        self.new[1][511] = 1
        self.new[0].append(1)
        for check in (self.compare, self.independently_check):
            with self.assertRaises(ValueError):
                check()

    def test_no_regrading_completed_answer(self):
        self.revised[0] = 'U10'
        with self.assertRaisesRegex(ValueError, 'judgment'):
            self.independently_check()

    def test_changed_input_missing_continuation_or_batch(self):
        with self.assertRaisesRegex(ValueError, 'prefill'):
            self.compare('other')
        for bad in (self.new[:-1], self.old):
            self.new = bad
            for check in (self.compare, self.independently_check):
                with self.assertRaises(ValueError):
                    check()

    def test_validate_limit_and_eos(self):
        class Tokenizer:
            eos_token_id = 2

            def __len__(self):
                return 3

        with trial.extended():
            for bad in ([1]*1025, [1]*513, [1, 2, 2]):
                with self.assertRaisesRegex(ValueError, 'Invalid sequence'):
                    trial.study.worlds.inspect(Tokenizer(), [bad]*8)
        self.new[-1].append(1)
        with self.assertRaisesRegex(ValueError, 'budget'):
            self.independently_check()

    def test_stopped_run_excludes_missing_rows_and_separates_failure_modes(self):
        rows = list(trial.parent.scenarios())[:8]
        meta = [dict(ended=True, status='observed', body=True) for _ in rows]
        labels = ['U10', 'U10', 'Y10', 'N10', 'N00', 'Y00', 'N01', 'N00']
        self.assertEqual(partial_metrics(rows, labels, meta), dict(
            available=8, missing=8, complete=8, correct=5, strict=4, unknown_as_no=1,
            success_as_no=1, false_success=1, unsupported_retry=1, both_complete=4, strict_pairs=2))
        meta[0]['ended'] = False
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            partial_metrics(rows, labels, meta)
        labels[0] = '---'
        self.assertEqual(partial_metrics(rows, labels, meta)['both_complete'], 3)
        with self.assertRaisesRegex(ValueError, 'first batch'):
            partial_metrics(rows*2, labels*2, meta*2)
