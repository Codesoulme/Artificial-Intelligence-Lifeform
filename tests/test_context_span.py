import unittest

import torch

from spora.research_context_span import ContextSpanSelector


class ContextSpanTests(unittest.TestCase):
    def test_suffix_changes_relative_prefix_scores(self):
        head = ContextSpanSelector(2, rank=1)
        with torch.no_grad():
            for parameter in head.parameters():
                parameter.zero_()
            head.context.weight[0, 1] = 1
            head.start_query.weight[0, 0] = 1
        first = torch.tensor([[[1., 0.], [-1., 0.], [0., 2.]]])
        second = first.clone()
        second[0, 2, 1] = -2
        mask = torch.ones(1, 3, dtype=torch.bool)
        logits_a, logits_b = head(first, mask)[0], head(second, mask)[0]
        # Single-token spans at indices 0 and 1 have opposite ordering.
        self.assertGreater(float(logits_a[1] - logits_a[5]), 0)
        self.assertLess(float(logits_b[1] - logits_b[5]), 0)

    def test_padding_is_excluded_and_empty_mask_rejected(self):
        head = ContextSpanSelector(3, rank=2)
        x = torch.randn(1, 3, 3)
        mask = torch.tensor([[True, True, False]])
        first = head(x, mask)
        x[:, 2] = 1000
        self.assertTrue(torch.equal(first, head(x, mask)))
        self.assertLess(float(first[0, 1 + 2 * 3 + 2]), -1e8)
        with self.assertRaises(ValueError):
            head(x, torch.zeros_like(mask))


if __name__ == '__main__':
    unittest.main()
