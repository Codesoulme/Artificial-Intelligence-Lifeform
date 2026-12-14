import unittest
import torch
from scripts.deepseek_spora_natural_write_span_diagnostic import selected_text


class NaturalWriteSpanDiagnosticTests(unittest.TestCase):
    def test_offsets_are_relative_to_user_text_and_noncontiguous_rejected(self):
        offsets = torch.tensor([[0, 0], [5, 6], [6, 7], [8, 9]])
        self.assertEqual(selected_text('小林子。', torch.tensor([0, 1, 1, 0], dtype=torch.bool),
                                       offsets, 5), '小林')
        self.assertIsNone(selected_text('小林子。', torch.tensor([0, 1, 0, 1], dtype=torch.bool),
                                        offsets, 5))
        self.assertIsNone(selected_text('小林子。', torch.tensor([1, 0, 0, 0], dtype=torch.bool),
                                        offsets, 5))


if __name__ == '__main__':
    unittest.main()
