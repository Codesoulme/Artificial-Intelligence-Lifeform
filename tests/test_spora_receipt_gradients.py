import unittest

from scripts import audit_spora_receipt_gradients as check
from scripts import verify_spora_receipt_gradients as verify

torch = check.torch


class ReceiptGradients(unittest.TestCase):
    def test_token_gram_matches_dense_with_variable_lengths(self):
        xs = [torch.arange(n*3, dtype=torch.double).reshape(n, 3)-2 for n in (1, 3, 5)]
        ys = [x[:, :2].flip(0) for x in xs]
        explicit = torch.stack([(y.T @ x).flatten() for x, y in zip(xs, ys)])
        torch.testing.assert_close(verify.gram(xs, ys), explicit @ explicit.T)
        with self.assertRaises(ValueError):
            verify.gram(xs, ys[:1]*3)

    def test_recount_rejects_wrong_action_and_changed_statistic(self):
        rows = [dict(action=(g, t), positive=mask[t], question='执行成功'*mask.count('1'))
                for g in range(4) for mask in ('00', '10', '01', '11') for t in (0, 1)]
        vectors = torch.eye(32, dtype=torch.double)
        expected, _ = check.geometry(vectors)
        verify.verify_geometry(vectors, rows, expected)
        with self.assertRaisesRegex(ValueError, 'Invalid action pairs'):
            verify.verify_geometry(vectors, [dict(rows[0], action=None), *rows[1:]], expected)
        expected['own']['ratios'][0] += 0.01
        with self.assertRaisesRegex(ValueError, 'Inconsistent statistic'):
            verify.verify_geometry(vectors, rows, expected)
        opposing = torch.tensor([1., 1., -1., 1., 1., -1., -1., -1.]*4, dtype=torch.double)
        expected, _ = check.geometry(opposing)
        verify.verify_geometry(torch.outer(opposing, opposing), rows, expected)

    def test_crossed_outcomes(self):
        masks = ('00', '10', '01', '11')
        for own in (False, True):
            seen = []
            for i, j in check.edges(own):
                seen.extend((i, j))
                self.assertEqual((i//8, i % 2), (j//8, j % 2))
                a, b = masks[i//2 % 4], masks[j//2 % 4]
                self.assertEqual(a[i % 2] != b[i % 2], own)
                self.assertEqual(a[1-i % 2] == b[1-i % 2], own)
            self.assertEqual(sorted(seen), list(range(32)))

    def test_opposed_and_shared(self):
        a = torch.tensor([1., 0.], dtype=torch.double)
        values = [a, a, -a, a, a, -a, -a, -a]*4
        stats, total = check.geometry(values)
        self.assertEqual(stats['own']['negative'], 16)
        self.assertEqual(stats['own']['mean_ratio'], 0)
        self.assertEqual(stats['other']['mean_cos'], 1)
        self.assertEqual(stats['sum_ratio'], 0)
        self.assertEqual(stats['cross_grid'], [None]*4)
        self.assertEqual(total.norm(), 0)
        stats, _ = check.geometry([a]*32)
        self.assertEqual(stats['cross_grid'], [1.]*4)
        self.assertEqual(stats['sum_ratio'], 1)

    def test_chain_rule_against_direct_autograd(self):
        x = torch.tensor([[1., 2., 3.], [-1., 0., 2.]], dtype=torch.double)
        down = torch.tensor([[1., -1., 0.]], dtype=torch.double)
        up = torch.zeros(2, 1, dtype=torch.double, requires_grad=True)
        weight = torch.eye(2, 3, dtype=torch.double, requires_grad=True)
        output = x @ (weight+up @ down).T
        dy, dense, actual = torch.autograd.grad(output.square().sum()*128, (output, weight, up))
        entry = dict(up=actual, dy=dy)
        g, u, err = check.dense(x, entry, down, 128)
        torch.testing.assert_close(g, dense/128)
        torch.testing.assert_close(u, actual/128)
        self.assertEqual(err, 0.)
        with self.assertRaises(ValueError):
            check.dense(x, dict(entry, up=-actual), down, 128)

    def test_rank_capture_is_basis_invariant(self):
        full = torch.diag(torch.tensor([3., 1.], dtype=torch.double))
        for scale in (0.2, 1., 30.):
            down = torch.tensor([[scale, 0.]], dtype=torch.double)
            result = check.alignment(full, full @ down.T, down)
            self.assertAlmostEqual(result['retained'], 0.9)
            self.assertAlmostEqual(result['ceiling'], 0.9)
            self.assertAlmostEqual(result['isotropic'], 0.5)
            self.assertAlmostEqual(result['lifted_cos']**2, 0.9)

    def test_missing_and_degenerate(self):
        with self.assertRaises(ValueError):
            check.geometry([torch.ones(2)]*31)
        for v in (0., float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                check.geometry([torch.tensor([v])]*32)
