import unittest

from scripts import score_spora_receipt_response as audit
from tests.test_spora_generation_trace import Tokenizer


class ReceiptResponseTests(unittest.TestCase):
    def setUp(self):
        self.tok = Tokenizer()
        self.labels = audit.binding.baseline('ledger')
        self.rows = {key: [[3, 2, 4 if i % 2 == int(key[-1]) else 3, 0] for i in range(8)]
                     for key in self.labels}

    def test_values_can_change_without_reasoning_change(self):
        result = audit.compare(self.tok, self.rows, self.labels)
        for counts in result.values():
            self.assertEqual(counts['both_correct'], 8)
            self.assertEqual(counts['reasoning_changed'], 0)
            self.assertEqual(counts['value_changed'], 8)
            self.assertEqual(counts['reversed'], 0)

    def test_changes_to_wording_and_grades_are_separate(self):
        self.labels['state0'][0] = 'U-'
        self.rows['state0'][0] = [3, 5, 2, 3, 0]
        self.labels['state1'][1] = 'U-'
        self.rows['state1'][1] = [4, 2, 4, 0]
        counts = audit.compare(self.tok, self.rows, self.labels)['state']
        self.assertEqual(counts['reasoning_changed_same_value'], 2)
        self.assertEqual(counts['reasoning_only'], 1)
        self.assertEqual(counts['normalized_changed'], 1)
        self.assertEqual(counts['both_correct'], 6)

    def test_reverse_and_denial_counts(self):
        self.labels['state0'][1], self.labels['state1'][1] = 'Y-', 'U-'
        self.labels['state0'][2] = 'R-'
        counts = audit.compare(self.tok, self.rows, self.labels)['state']
        self.assertEqual(counts['reversed'], 1)
        self.assertEqual(counts['denied_acceptance'], 1)
        self.assertEqual(counts['both_correct'], 6)

    def test_incomplete_and_inconsistent_data(self):
        for seq in ([3, 2, 4], [3, 2, 0], [2, 4, 0], [3, 2, 2, 4, 0], [3, 2, 4, 0, 0]):
            with self.subTest(seq=seq), self.assertRaises(ValueError):
                audit.segments(self.tok, seq)
        self.rows['clock0'][0] = self.rows['clock1'][0]
        with self.assertRaisesRegex(ValueError, 'identical answer'):
            audit.compare(self.tok, self.rows, self.labels)
