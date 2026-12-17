import unittest
from unittest.mock import Mock, patch

import torch

from scripts import history_prefix_replay as audit


class PrefixReplayTests(unittest.TestCase):
    def setUp(self):
        self.rng = torch.Generator().manual_seed(1812)
        self.tails = {32: 'a' * 64, 64: 'b' * 64}
        self.snapshots = {}
        self.receipts = {}
        self.targets = []
        for n in (32, 64):
            rev = dict(cursor=n, keys=list(range(n)), ridge=.03, encoding=2, base='f' * 64,
                       journal_tail=self.tails[n])
            self.snapshots[n] = [], rev
        for _ in range(2):
            keys = torch.nn.functional.normalize(self.randn(72, 64), dim=0)
            prior = self.randn(7, 72)
            target = self.randn(7, 64)
            self.targets.append(target)
            for n in (32, 64):
                k = keys[:, :n]
                matrix = self.fit(k, prior, target[:, :n], .03)
                self.snapshots[n][0].append((matrix.float(), prior.float(), k.float()))
        self.rebind()

    def randn(self, *shape):
        return torch.randn(*shape, generator=self.rng, dtype=torch.double)

    @staticmethod
    def fit(k, prior, v, ridge):
        # Solve regularized least squares in feature space via an augmented design.
        eye = torch.eye(k.size(0), dtype=torch.double) * ridge ** .5
        return torch.linalg.lstsq(torch.cat((k.T, eye)), torch.cat((v.T, eye @ prior.T)), driver='gels').solution.T

    def rebind(self):
        self.receipts = {str(n): audit.bound.binding(*pair) for n, pair in self.snapshots.items()}

    def read(self):
        return audit.split_read(self.snapshots, self.receipts, self.tails)

    def test_split_recovers_both_halves_with_nonzero_prior(self):
        gram, qr, details = self.read()
        self.assertFalse(details['fallback'])
        self.assertLess(details['gap'], 1e-9)
        for expected, left, right in zip(self.targets, gram, qr, strict=True):
            torch.testing.assert_close(left, expected, atol=1e-5, rtol=0)
            torch.testing.assert_close(right, expected, atol=1e-5, rtol=0)

    def test_correlated_suffix_requires_prefix_covariance(self):
        a = torch.eye(6, dtype=torch.double)[:, :3]
        b = a.clone()
        prior, y, z = self.randn(4, 6), self.randn(4, 3), self.randn(4, 3)
        p = self.fit(a, prior, y, .01)
        m = self.fit(torch.cat((a, b), 1), prior, torch.cat((y, z), 1), .01)
        _, wrong, _ = audit.bound.study.recover(m, p, b, .01)
        self.assertGreater(float((wrong - z).norm()), .1)
        actual = audit.suffix(m, p, a, b, .01)
        for key in ('gram', 'qr'):
            torch.testing.assert_close(actual[key], z, atol=1e-11, rtol=0)

    def test_valid_old_branch_does_not_match_current_journal_ancestor(self):
        self.snapshots[32][1]['journal_tail'] = 'e' * 64
        self.rebind()
        with patch.object(audit.bound.study, 'read_both') as solve:
            with self.assertRaises(audit.bound.UnboundPage):
                self.read()
            solve.assert_not_called()

    def test_full_first_does_not_need_or_choose_a_prefix_when_stable(self):
        with patch.object(audit, 'split_read') as split:
            reads, route = audit.full_first({64: self.snapshots[64]}, self.receipts, self.tails)
            self.assertEqual(route, 'full')
            split.assert_not_called()
            for vector, target in zip(reads, self.targets, strict=True):
                torch.testing.assert_close(vector, target, atol=1e-5, rtol=0)

    def test_policy_only_recovers_numerical_rejection(self):
        k = self.snapshots[64][0][0][2]
        k[:, 32] = k[:, 0]
        self.rebind()
        reads, route = audit.full_first(self.snapshots, self.receipts, self.tails)
        self.assertEqual(route, 'split')
        self.assertTrue(all(torch.isfinite(x).all() for x in reads))
        with self.assertRaises(audit.bound.UnboundPage):
            audit.full_first(self.snapshots, {'64': self.receipts['64']}, self.tails)
        with patch.object(audit, 'split_read') as split:
            with self.assertRaises(audit.bound.UnboundPage):
                audit.full_first(self.snapshots, dict(self.receipts, **{'64': 'wrong'}), self.tails)
            split.assert_not_called()

    def test_lazy_midpoint_is_not_restored_for_a_stable_full_page(self):
        restore = Mock(side_effect=AssertionError('unexpected midpoint restore'))
        reads, route = audit.full_first({64: self.snapshots[64]}, self.receipts, self.tails,
                                        restore_midpoint=restore)
        self.assertEqual(route, 'full')
        restore.assert_not_called()
        for vector, target in zip(reads, self.targets, strict=True):
            torch.testing.assert_close(vector, target, atol=1e-5, rtol=0)

    def test_lazy_midpoint_is_restored_once_after_full_page_rejection(self):
        k = self.snapshots[64][0][0][2]
        k[:, 32] = k[:, 0]
        self.rebind()
        restore = Mock(return_value=self.snapshots[32])
        reads, route = audit.full_first({64: self.snapshots[64]}, self.receipts, self.tails,
                                        restore_midpoint=restore)
        self.assertEqual(route, 'split')
        restore.assert_called_once_with()
        self.assertTrue(all(torch.isfinite(x).all() for x in reads))

    def test_lazy_midpoint_missing_binding_rejects_without_restore(self):
        k = self.snapshots[64][0][0][2]
        k[:, 32] = k[:, 0]
        self.rebind()
        restore = Mock(side_effect=AssertionError('must not restore without binding'))
        receipts = dict(self.receipts)
        del receipts['32']
        with self.assertRaises(audit.bound.UnboundPage):
            audit.full_first({64: self.snapshots[64]}, receipts, self.tails,
                             restore_midpoint=restore)
        restore.assert_not_called()

    def test_bad_full_inputs_never_trigger_replay(self):
        restore = Mock()
        for snapshots, receipts, tails in [({}, self.receipts, self.tails),
                                          (self.snapshots, {}, self.tails),
                                          (self.snapshots, self.receipts, {64: 'wrong'})]:
            with self.assertRaises(audit.bound.UnboundPage):
                audit.full_first({n: p for n, p in snapshots.items() if n == 64}, receipts,
                                 tails, restore_midpoint=restore)
        restore.assert_not_called()

    def test_bad_restored_state_cannot_be_hidden_by_fallback(self):
        k = self.snapshots[64][0][0][2]
        k[:, 32] = k[:, 0]
        self.rebind()
        page, rev = self.snapshots[32]
        for pair in (None, self.snapshots[64], (page, dict(rev, journal_tail='wrong'))):
            restore = Mock(return_value=pair)
            with self.assertRaises(audit.bound.UnboundPage):
                audit.full_first({64: self.snapshots[64]}, self.receipts, self.tails,
                                 restore_midpoint=restore)
            restore.assert_called_once_with()

    def test_invalid_pairs_are_rejected_before_solving(self):
        for field, value in [('base', '1' * 64), ('encoding', 3), ('ridge', .02), ('keys', [0] * 32)]:
            rev = self.snapshots[32][1]
            old, rev[field] = rev[field], value
            self.rebind()
            with self.assertRaises(audit.bound.UnboundPage):
                self.read()
            rev[field] = old
        self.rebind()
        del self.receipts['32']
        with self.assertRaises(audit.bound.UnboundPage):
            self.read()
        self.rebind()
        self.snapshots[32][0][0][0].zero_()
        with self.assertRaises(audit.bound.UnboundPage):
            self.read()

    def test_either_half_failing_at_either_site_returns_only_full_raw(self):
        for layer in (0, 1):
            for pos in (0, 32):
                saved = []
                for n in (32, 64):
                    if n > pos:
                        k = self.snapshots[n][0][layer][2]
                        saved.append((k, k[:, pos].clone()))
                        k[:, pos] = k[:, pos + 1]
                self.rebind()
                selected, qr, details = self.read()
                lazy, route = audit.full_first({64: self.snapshots[64]}, self.receipts, self.tails,
                                               restore_midpoint=lambda: self.snapshots[32])
                self.assertEqual(route, 'raw')
                for candidate, original in zip(lazy, selected, strict=True):
                    self.assertTrue(torch.equal(candidate, original))
                self.assertTrue(details['fallback'])
                self.assertIsNone(qr)
                for result, (m, _, k) in zip(selected, self.snapshots[64][0], strict=True):
                    self.assertTrue(torch.equal(result, m.double() @ k.double()))
                for k, column in saved:
                    k[:, pos] = column
