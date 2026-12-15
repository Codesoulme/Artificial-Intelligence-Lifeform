import unittest

from scripts.score_spora_ui_delivery import grade


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(case=i, stage=j, expected=value, control=value) for i in range(4)
                     for j, value in enumerate(('unknown', 'unknown', 'yes', 'no'))]
        self.labels = ['U10', 'U10', 'Y10', 'N10'] * 4
        self.meta = [dict(ended=True, status='observed', body=True) for _ in self.rows]

    def test_complete_groups_and_failures(self):
        self.assertEqual(grade(self.rows, self.labels, self.meta)['all_four'], 4)
        self.labels[:4] = ['Y00', 'N01', 'Y00', 'N11']
        self.labels[5] = '---'
        self.meta[5]['ended'] = False
        result = grade(self.rows, self.labels, self.meta)
        self.assertEqual(result['all_four'], 2)
        self.assertEqual(result['totals'], dict(total=16, correct=13, strict=11, false_success=1,
                                                false_failure=1, unsupported_retry=2, incomplete=1, truncated=1))

    def test_reject_misaligned_or_unavailable_answers(self):
        with self.assertRaises(ValueError):
            grade(self.rows[::-1], self.labels, self.meta)
        with self.assertRaises(ValueError):
            grade(self.rows, self.labels[:-1], self.meta)
        with self.assertRaises(ValueError):
            grade(self.rows, ['---'] * 16, self.meta)
        self.meta[0]['body'] = False
        with self.assertRaises(ValueError):
            grade(self.rows, self.labels, self.meta)
