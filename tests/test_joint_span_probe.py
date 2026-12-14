import unittest

import torch

from scripts.deepseek_spora_joint_span_probe import SpanSelector, evaluate, pack


class JointSpanProbeTests(unittest.TestCase):
    def test_pack_and_decode_single_or_abstain(self):
        rows = [dict(features=torch.zeros(3, 4), labels=[False, True, False],
                     representable=True, group='single', gold=torch.tensor([False, True, False]),
                     offsets=[(0, 1), (1, 2), (2, 3)], digest='a'),
                dict(features=torch.zeros(2, 4), labels=[False, False],
                     representable=True, group='none', gold=torch.tensor([False, False]),
                     offsets=[(0, 1), (1, 2)], digest='b')]
        x, mask, target, usable = pack(rows)
        self.assertEqual(target.tolist(), [5, 0])
        self.assertTrue(bool(usable.all()))
        scores = torch.zeros(2, 10)
        scores[0, 5] = 1
        scores[1, 0] = 1
        summary, _ = evaluate(rows, scores, .5)
        self.assertEqual(summary['single']['exact'], 1)
        self.assertEqual(summary['none']['accepted'], 0)
        self.assertEqual(SpanSelector(4)(x, mask).shape, (2, 10))

    def test_unrepresentable_single_is_excluded_from_training(self):
        item = dict(features=torch.zeros(1, 2), labels=[True], representable=False, group='single')
        self.assertFalse(bool(pack([item])[3][0]))


if __name__ == '__main__':
    unittest.main()
