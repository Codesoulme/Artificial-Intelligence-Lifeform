import unittest

from scripts.deepseek_spora_dense_route_diagnostic import best_threshold


class DenseRouteDiagnosticTests(unittest.TestCase):
    def test_same_case_gate_counts_false_accepts_and_rejects(self):
        rows = [
            {'top_score': 0.9, 'expected': 'known'},
            {'top_score': 0.8, 'expected': 'known'},
            {'top_score': 0.85, 'expected': None},
            {'top_score': 0.2, 'expected': None},
        ]
        result = best_threshold(rows)
        self.assertEqual(result['cases'], 4)
        self.assertEqual(result['correct'], 3)
        self.assertEqual(result['false_accepts'] + result['false_rejects'], 1)
        self.assertEqual(result['positives'], 2)


if __name__ == '__main__':
    unittest.main()
