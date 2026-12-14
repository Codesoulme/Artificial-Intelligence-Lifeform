import unittest

from scripts.deepseek_spora_span_consensus_news_audit import agreed_single


class SpanConsensusTests(unittest.TestCase):
    def test_requires_one_identical_span(self):
        self.assertEqual(agreed_single([[1, 2]], [[1, 2]]), [1, 2])
        self.assertEqual(agreed_single([[1]], [[1, 2]]), [])
        self.assertEqual(agreed_single([[1], [3]], [[1]]), [])
        self.assertEqual(agreed_single([], []), [])


if __name__ == '__main__':
    unittest.main()
