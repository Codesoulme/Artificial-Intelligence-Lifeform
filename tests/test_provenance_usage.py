import unittest

from spora.provenance_usage import provenance_usage


class ProvenanceUsageTests(unittest.TestCase):
    def test_exact_and_partial_evidence_are_distinguished(self):
        evidence = '底座权重是 DeepSeek-R1-Distill-Qwen-1.5B。'
        exact = provenance_usage(evidence, [evidence])
        self.assertTrue(exact['exact_evidence_contained'])
        self.assertEqual(exact['max_evidence_coverage'], 1.0)
        partial = provenance_usage(
            '底座是 DeepSeek-R1 蒸馏模型。',
            [evidence],
        )
        self.assertFalse(partial['exact_evidence_contained'])
        self.assertGreater(partial['max_evidence_coverage'], 0.0)
        self.assertLess(partial['max_evidence_coverage'], 1.0)

    def test_no_evidence_returns_zero_usage(self):
        result = provenance_usage('普通回答。', [])
        self.assertEqual(result['max_evidence_coverage'], 0.0)
        self.assertFalse(result['evidence_used_threshold'])


if __name__ == '__main__':
    unittest.main()
