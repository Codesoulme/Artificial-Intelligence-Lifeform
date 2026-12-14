import unittest

import torch

from scripts.deepseek_spora_subject_span_type_probe import token_span


class SubjectSpanTypeProbeTests(unittest.TestCase):
    def test_exact_and_crossing_offsets(self):
        offsets = torch.tensor([[0, 0], [4, 5], [5, 6], [6, 8]])
        allowed = torch.tensor([False, True, True, True])
        mask, exact = token_span(offsets, 4, 0, 2, allowed)
        self.assertTrue(exact)
        self.assertEqual(mask.tolist(), [False, True, True, False])
        _, exact = token_span(offsets, 4, 2, 3, allowed)
        self.assertFalse(exact)


if __name__ == '__main__':
    unittest.main()
