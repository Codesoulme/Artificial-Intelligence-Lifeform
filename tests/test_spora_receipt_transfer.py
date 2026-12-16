import unittest

from scripts import spora_receipt_transfer as study

torch = study.torch


class ReceiptTransfer(unittest.TestCase):
    def test_excluded_grid_cannot_choose_basis(self):
        grid = torch.diag(torch.arange(1, 7, dtype=torch.double))
        down = torch.eye(4, 6, dtype=torch.double)
        train, bases = study.fit([grid, -grid*100, grid, grid], 1, down)
        torch.testing.assert_close(train, grid*3)
        b = bases['calibrated']
        torch.testing.assert_close(b @ b.T, torch.diag(torch.tensor([0., 0., 1., 1., 1., 1.], dtype=torch.double)))
        for basis in bases.values():
            torch.testing.assert_close(basis.T @ basis, torch.eye(4, dtype=torch.double))

    def test_perfect_energy_can_be_wrong_direction(self):
        x = torch.eye(4, dtype=torch.double)
        for sign in (-1, 1):
            stats = study.measure(x, 8*sign*x, x, [(x, x*sign)]*8)
            self.assertEqual(stats['energy'], 1)
            self.assertEqual(stats['cosine'], sign)
            self.assertEqual(stats['own'], 4 if sign == 1 else 0)
            self.assertEqual(stats['other_drift'], 0)

    def test_paired_direction_and_gate(self):
        scores = study.paired([1, 1, -1, 1, 1, -1, -1, -1])
        self.assertEqual(scores, dict(own=0, other=2, own_shift=0, other_drift=0))
        control = dict(energy=0.01, own=0, other=1)
        new = dict(energy=0.2, own=1, other=2, cosine=0.01)
        fold = dict(original=control, fixed=control, calibrated=new)
        self.assertTrue(study.passes([fold]*4))
        for change in (dict(cosine=-0.01), dict(energy=0.01), dict(own=0), dict(other=0)):
            bad = dict(fold, calibrated=dict(new, **change))
            self.assertFalse(study.passes([fold]*3+[bad]))
