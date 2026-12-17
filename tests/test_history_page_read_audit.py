import unittest

import torch

from scripts.history_page_read_audit import UnstableAddresses, recover


class PageReadTests(unittest.TestCase):
    def test_batch_ridge_reference_and_preservation(self):
        rng = torch.Generator().manual_seed(17)
        keys = torch.nn.functional.normalize(torch.randn(13, 6, generator=rng, dtype=torch.double), dim=0)
        prior = torch.randn(5, 13, generator=rng, dtype=torch.double)
        targets = torch.randn(5, 6, generator=rng, dtype=torch.double)
        ridge = .1
        # Independent normal equations in feature space rather than event space.
        operator = keys @ keys.T + ridge * torch.eye(13, dtype=torch.double)
        matrix = torch.linalg.solve(operator, keys @ targets.T + ridge * prior.T).T
        originals = [x.clone() for x in (matrix, prior, keys)]
        raw, fixed, _ = recover(matrix, prior, keys, ridge)
        self.assertGreater(float((raw - targets).norm()), .01)
        torch.testing.assert_close(fixed, targets, atol=1e-10, rtol=0)
        for tensor, before in zip((matrix, prior, keys), originals):
            self.assertTrue(torch.equal(tensor, before))

    def test_reject_unidentifiable_or_unstable_addresses(self):
        matrix = torch.eye(2)
        for keys in (torch.ones(2, 2), torch.diag(torch.tensor([1., .005])), torch.zeros(2, 1)):
            with self.assertRaises(UnstableAddresses):
                recover(matrix, matrix, keys, .01)
        for keys in (torch.ones(2, 3), torch.empty(2, 0), torch.full((2, 1), float('nan'))):
            with self.assertRaises(ValueError):
                recover(matrix, matrix, keys, .01)
        for ridge in (0., -1., float('inf')):
            with self.assertRaises(ValueError):
                recover(matrix, matrix, matrix, ridge)
