import unittest

from scripts.deepseek_spora_span_cluener_audit import char_mask


class SpanCluenerAuditTests(unittest.TestCase):
    def test_character_mask_merges_overlaps_and_empty_spans(self):
        self.assertEqual(char_mask(6, [(1, 3), (2, 5)]).tolist(),
                         [False, True, True, True, True, False])
        self.assertEqual(char_mask(3, []).tolist(), [False, False, False])


if __name__ == '__main__':
    unittest.main()
