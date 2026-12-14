import unittest

import torch

from spora.weight_merge import blend_tensor_


class WeightMergeTests(unittest.TestCase):
    def test_blend_is_in_place_and_bounded(self):
        target = torch.tensor([2.0, 4.0])
        source = torch.tensor([0.0, 2.0])
        blend_tensor_(target, source, 0.25)
        self.assertTrue(torch.allclose(target, torch.tensor([1.5, 3.5])))

    def test_shape_mismatch_is_rejected(self):
        with self.assertRaises(ValueError):
            blend_tensor_(
                torch.zeros(2),
                torch.zeros(3),
                0.5,
            )


if __name__ == '__main__':
    unittest.main()
