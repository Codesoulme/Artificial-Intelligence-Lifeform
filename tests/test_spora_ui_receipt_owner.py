import unittest

from scripts.audit_spora_ui_receipt_owner import scenarios
from scripts.score_spora_ui_receipt_owner import pairs


class ReceiptOwnerTests(unittest.TestCase):
    def setUp(self):
        self.rows = list(scenarios())
        self.labels = ['U10', 'U10', 'Y10', 'N10'] * 4

    def test_complete_pairs_and_target_balance(self):
        self.assertEqual(pairs(self.rows, self.labels), dict(success_pairs=4, rejection_pairs=4,
                         matches_other_outcome=0, opposite_known=0))
        for i in range(16):
            if i % 4 < 2:
                self.assertEqual(sum(x != y for x, y in zip(self.rows[i]['question'],
                                 self.rows[i+2]['question'], strict=True)), 1)

    def test_copy_reversal_truncation_and_unsupported_claim(self):
        self.labels[:8] = ['Y00', 'N00', 'N00', 'Y00', '---', 'U10', 'Y10', 'N00']
        self.assertEqual(pairs(self.rows, self.labels), dict(success_pairs=2, rejection_pairs=2,
                         matches_other_outcome=2, opposite_known=2))

    def test_question_overrides_metadata(self):
        first = self.rows[0]
        for edit in (dict(question=self.rows[2]['question']), dict(owner=first['target']),
                     dict(expected='yes', control='yes'), dict(outcome='拒绝'),
                     dict(question=first['question'].replace('导出账单', '打印票据'))):
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                pairs([{**first, **edit}, *self.rows[1:]], self.labels)

    def test_missing_or_repeated_group(self):
        for rows in (self.rows[:-1], self.rows[:12]+self.rows[:4], self.rows[::-1]):
            with self.assertRaises(ValueError):
                pairs(rows, self.labels)
