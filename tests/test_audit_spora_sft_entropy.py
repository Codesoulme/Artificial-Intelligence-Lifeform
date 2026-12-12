import unittest

from scripts.audit_spora_sft_entropy import summarize


class SFTEntropyAuditTests(unittest.TestCase):
    def test_summary_groups_requests_and_tokens(self):
        rows = [
            {'group': 'a', 'answer_tokens': 2, 'mean_entropy': 1.0, 'mean_nll': 2.0},
            {'group': 'a', 'answer_tokens': 4, 'mean_entropy': 3.0, 'mean_nll': 4.0},
            {'group': 'b', 'answer_tokens': 6, 'mean_entropy': 5.0, 'mean_nll': 6.0},
        ]
        result = summarize(rows)
        self.assertEqual(result['a']['requests'], 2)
        self.assertEqual(result['a']['answer_tokens'], 6)
        self.assertEqual(result['a']['mean_entropy'], 2.0)
        self.assertEqual(result['b']['mean_nll'], 6.0)
        self.assertEqual(result['all']['requests'], 3)
        self.assertEqual(result['all']['answer_tokens'], 12)
        self.assertEqual(result['all']['mean_entropy'], 3.0)


if __name__ == '__main__':
    unittest.main()
