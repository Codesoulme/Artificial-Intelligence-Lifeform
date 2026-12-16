import unittest

from scripts import audit_spora_interval_order as trial
from scripts import score_spora_interval_order as score


class IntervalOrderTests(unittest.TestCase):
    def setUp(self):
        self.rows = list(trial.rows())
        self.labels = [r['expected']+'11' for r in self.rows]

    def test_same_evidence_and_balanced_current(self):
        score.check(self.rows)
        for left, right in zip(self.rows[::2], self.rows[1::2], strict=True):
            self.assertCountEqual(left['question'].splitlines(), right['question'].splitlines())
        for order in ('time', 'entity'):
            current = [r['expected'] for r in self.rows if r['order'] == order and r['scenario'] == 'now']
            self.assertCountEqual(current, 'NYNY')

    def test_reject_wrong_fact_and_key(self):
        for index in (0, 1):
            for edit in [dict(expected='Y'), dict(question=self.rows[index]['question'].replace('周二', '周四'))]:
                bad = self.rows.copy()
                bad[index] = dict(bad[index], **edit)
                with self.assertRaises(ValueError):
                    score.check(bad)

    def test_restating_is_not_judging(self):
        result = score.grade(self.rows, ['Y10']*32)
        for arm in result['metrics'].values():
            self.assertEqual(arm['interval']['restated'], 8)
            self.assertEqual(arm['interval']['correct'], 4)
            self.assertEqual(arm['mover_pairs']['correct'], 0)
        self.assertFalse(result['passed'])
        with self.assertRaises(ValueError):
            score.grade(self.rows, ['Y11']*32)

    def test_gate_counts_matched_items(self):
        self.assertFalse(score.grade(self.rows, self.labels)['passed'])
        self.labels[0] = 'Y10'
        result = score.grade(self.rows, self.labels)
        self.assertTrue(result['passed'])
        self.assertEqual(result['gained'], [0])
        self.assertEqual(result['switched'], 1)
        self.labels[5] = '---'
        result = score.grade(self.rows, self.labels)
        self.assertFalse(result['passed'])
        self.assertEqual(result['comparable'], 15)
        self.assertEqual(result['lost'], [2])
        self.labels[5] = 'U10'
        self.assertFalse(score.grade(self.rows, self.labels)['passed'])

    def test_controls_required_even_without_regressions(self):
        for indices in ((4, 12, 20, 28), (6, 30)):
            labels = self.labels.copy()
            labels[0] = '---'
            for i in indices:
                labels[i] = labels[i+1] = 'A00'
            self.assertFalse(score.grade(self.rows, labels)['passed'])
