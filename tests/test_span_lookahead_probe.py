import unittest

import torch
from torch.nn import functional as F

from scripts.deepseek_spora_span_lookahead_probe import lookahead, make_examples


class SpanLookaheadProbeTests(unittest.TestCase):
    def test_future_states_and_zero_padding(self):
        x = torch.tensor([[1., 3.], [4., 2.], [0., 5.]])
        output = lookahead(x)
        normalized = F.layer_norm(x, (2,))
        torch.testing.assert_close(output[0, :2], normalized[0])
        torch.testing.assert_close(output[0, 2:4], normalized[1])
        torch.testing.assert_close(output[0, 4:], normalized[2])
        torch.testing.assert_close(output[-1, 2:], torch.zeros(4))

    def test_rejects_bad_input_and_overlapping_splits(self):
        with self.assertRaises(ValueError):
            lookahead(torch.zeros(0, 3))
        with self.assertRaises(ValueError):
            lookahead(torch.zeros(3, 4, dtype=torch.long))
        train = {row['text'] for row in make_examples('train')}
        test = {row['text'] for row in make_examples('test')}
        self.assertFalse(train & test)


if __name__ == '__main__':
    unittest.main()
