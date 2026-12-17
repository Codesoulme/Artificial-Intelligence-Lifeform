from types import SimpleNamespace
import unittest

import torch

from scripts import history_page_stability as study


class StabilityTests(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(137)
        self.ridge = .01
        self.page, self.targets = [], []
        for _ in study.LAYERS:
            k = torch.nn.functional.normalize(torch.randn(9, 4, generator=rng, dtype=torch.double), dim=0)
            v = torch.randn(3, 4, generator=rng, dtype=torch.double)
            m0 = torch.randn(3, 9, generator=rng, dtype=torch.double)
            # Independent feature-space fit, not the event-space reconstruction equation.
            op = k @ k.T + self.ridge * torch.eye(9, dtype=torch.double)
            m = torch.linalg.solve(op, k @ v.T + self.ridge * m0.T).T
            self.page.append((m, m0, k))
            self.targets.append(v)

    def test_sequences_are_fixed_prefixes(self):
        probe = SimpleNamespace(KEYS=(6, 22, 35, 51, 16, 27, 42, 10))
        config = SimpleNamespace(memory_width=64, time_count=64, key_count=64)
        cases = dict(study.sequences(probe, config))
        self.assertEqual(len(cases), 7)
        for direction, order in [('forward', [2, 3, 4, 5]), ('reverse', [5, 4, 3, 2])]:
            full = cases[direction + '-64']
            self.assertEqual([k for k, _ in full], order * 16)
            self.assertEqual([v for _, v in full[:8]], [0, 3, 6, 1, 1, 4, 7, 2])
            for length in (8, 32):
                self.assertEqual(cases[f'{direction}-{length}'], full[:length])
        self.assertEqual(cases['legacy-64'][:4], [(0, 0), (1, 1), (0, 1), (1, 2)])

    def test_independent_qr_and_gram(self):
        selected, diag, fallback = study.read_both(self.page, self.ridge)
        self.assertFalse(fallback)
        for read, item, target in zip(selected, diag, self.targets, strict=True):
            for result in (read, item['gram'], item['qr']):
                torch.testing.assert_close(result, target, atol=1e-10, rtol=0)

    def test_fallback_is_atomic_in_either_direction(self):
        for failed in (0, 1):
            page = list(self.page)
            m, prior, k = page[failed]
            page[failed] = m, prior, k[:, [0, 0, 2, 3]]
            selected, diag, fallback = study.read_both(page, self.ridge)
            self.assertTrue(fallback)
            self.assertIn('rejected', diag[failed])
            self.assertNotIn('qr', diag[failed])
            self.assertFalse(torch.equal(diag[1 - failed]['gram'], selected[1 - failed]))
            for read, (matrix, _, keys) in zip(selected, page, strict=True):
                self.assertTrue(torch.equal(read, matrix @ keys))

    def test_swap_can_pass_both_solvers_and_still_read_the_wrong_event(self):
        page = study.change(self.page, 'swap_five')
        selected, diag, fallback = study.read_both(page, self.ridge)
        self.assertFalse(fallback)
        self.assertLess(study.max_error(selected[0], diag[0]['qr']), 1e-10)
        self.assertGreater(study.max_error(selected[0], self.targets[0]), .1)
        torch.testing.assert_close(selected[0], self.targets[0][:, [1, 0, 2, 3]])
        torch.testing.assert_close(selected[1], self.targets[1])

    def test_perturbations_are_isolated(self):
        snapshots = [[x.clone() for x in site] for site in self.page]
        for variant in study.VARIANTS:
            for layer, old, trial in zip(study.LAYERS, self.page, study.change(self.page, variant), strict=True):
                self.assertEqual(torch.equal(old[0], trial[0]), variant != 'fp16')
                self.assertTrue(torch.equal(old[1], trial[1]))
                changed = variant in ('drift', 'swap') or (variant == 'swap_five' and layer == 5)
                self.assertEqual(not torch.equal(old[2], trial[2]), changed)
                if variant == 'drift':
                    self.assertTrue(torch.equal(old[2][:, 1:], trial[2][:, 1:]))
                    self.assertAlmostEqual(float(trial[2][:, 0].norm()), 1.)
        for site, before in zip(self.page, snapshots, strict=True):
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(site, before, strict=True)))

    def test_source_check_does_not_accept_swapped_times(self):
        row = dict(action='new', source='direct', quality=1., valid_at=0)
        other = dict(row, valid_at=1)
        actions = ['new', 'new']
        self.assertEqual(study.source_errors([row, other], actions), [])
        self.assertEqual(study.source_errors([other, row], actions), [0, 1])
        self.assertEqual(study.source_errors([row, dict(source=None)], actions), [1])
