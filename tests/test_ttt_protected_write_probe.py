import unittest

import torch
from torch.nn import functional as F

from scripts.deepseek_spora_ttt_protected_write_probe import protected_write


class ProtectedWriteTests(unittest.TestCase):
    def test_write_preserves_protected_key_and_changes_target_key(self):
        weight = torch.zeros(2, 3)
        old = torch.tensor([1., 0., 0.])
        new = torch.tensor([0.8, 0.6, 0.])
        protected_write(weight, old, torch.tensor([1., 2.]), [], eta=1., ridge=.001)
        before = F.linear(old, weight).clone()
        old_new = F.linear(new, weight).clone()
        protected_write(weight, new, torch.tensor([3., -1.]), [old], eta=1., ridge=.001)
        torch.testing.assert_close(F.linear(old, weight), before, rtol=1e-5, atol=1e-5)
        self.assertGreater(float((F.linear(new, weight) - old_new).norm()), 0.1)

    def test_degenerate_or_invalid_keys_fail_before_mutation(self):
        weight = torch.ones(2, 3)
        before = weight.clone()
        key = torch.tensor([1., 0., 0.])
        for protected in ([key], [torch.zeros(3)]):
            with self.assertRaises(ValueError):
                protected_write(weight, key, torch.ones(2), protected, eta=.5, ridge=1.)
            torch.testing.assert_close(weight, before, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
