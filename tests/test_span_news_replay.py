import unittest

import torch

from scripts.deepseek_spora_span_news_replay import assess


class SpanNewsReplayTests(unittest.TestCase):
    def test_exact_and_false_single_are_separate_metrics(self):
        items = [
            {'group': 'single', 'digest': 'a', 'representable': True,
             'gold': torch.tensor([True, True, False]), 'offsets': [(0, 1), (1, 2), (2, 3)]},
            {'group': 'multiple', 'digest': 'b', 'representable': True,
             'gold': torch.tensor([True, False, True]), 'offsets': [(0, 1), (1, 2), (2, 3)]},
            {'group': 'none', 'digest': 'c', 'representable': True,
             'gold': torch.tensor([False, False, False]), 'offsets': [(0, 1), (1, 2), (2, 3)]},
        ]
        summary, _ = assess(items, [[.9, .9, .1], [.9, .1, .1], [.1, .1, .1]], .5)
        self.assertEqual(summary['single']['exact'], 1)
        self.assertEqual(summary['multiple']['single'], 1)
        self.assertEqual(summary['multiple']['exact'], 0)
        self.assertEqual(summary['none']['single'], 0)


if __name__ == '__main__':
    unittest.main()
