import math
import unittest

import torch

from spora.research_independent_roles import IndependentRoles
from spora.research_role_routing import RoleRouting, density


class RoleRoutingTests(unittest.TestCase):
    def setUp(self):
        basis = torch.eye(16)
        self.anchors = basis[:12]
        self.key = .5*basis[0] + .5*basis[1] + math.sqrt(.5)*basis[12]
        self.query = .79*basis[0] + math.sqrt(1-.79**2)*basis[12]
        self.model = IndependentRoles(torch.zeros(16, 3), self.anchors, {'unit': self.key})
        self.model.refresh({'unit': (1, (('decision', 'source'),))})

    def test_leave_one_out_density_and_ten_neighbor_mean(self):
        own = density(self.anchors, self.anchors, exclude_self=True)
        self.assertTrue(torch.equal(own, torch.zeros_like(own)))
        self.assertAlmostEqual(float(density(self.key[None], self.anchors)[0]), .1)
        with self.assertRaises(ValueError):
            density(self.anchors.flip(0), self.anchors, exclude_self=True)
        with self.assertRaises(ValueError):
            density(self.key[None], self.anchors[:10])

    def test_density_can_decline_a_marginal_match_without_changing_the_fit(self):
        router = RoleRouting(self.model)
        bank = self.model.units['unit'][1]
        values = bank.values.clone()
        parent, methods = router.read(self.query)
        self.assertEqual(methods['raw'][2], 'unit')
        for method in ('local', 'agree'):
            self.assertEqual(methods[method], (parent, parent, None))
        self.assertTrue(torch.equal(bank.values, values))

    def test_equal_to_full_two_sided_ranking_with_fixed_query_term(self):
        router = RoleRouting(self.model)
        candidates = torch.cat((self.anchors, self.key[None])).double()
        for x in (self.key, self.query, *self.anchors):
            similarity = candidates @ x.double()
            scores = 2*similarity - torch.cat(router.radii) - similarity.topk(10).values.mean()
            winner = 'unit' if scores[-1] > scores[:-1].max()+2e-6 else None
            self.assertEqual(router.read(x)[1]['local'][2], winner)

    def test_exact_match_and_protected_queries(self):
        router = RoleRouting(self.model)
        for result in router.read(self.key)[1].values():
            self.assertEqual(result, (1, 1, 'unit'))
        for x in self.anchors:
            parent, results = router.read(x)
            for choice in results.values():
                self.assertEqual(choice, (parent, parent, None))

    def test_refresh_expires_old_router_and_withdrawal_removes_all_predictions(self):
        old = RoleRouting(self.model)
        self.model.refresh({})
        with self.assertRaisesRegex(ValueError, 'refresh'):
            old.read(self.key)
        parent, results = RoleRouting(self.model).read(self.key)
        self.assertTrue(all(r == (parent, parent, None) for r in results.values()))

    def test_other_queries_do_not_calibrate_the_router(self):
        router = RoleRouting(self.model)
        original = router.read(self.query)
        for x in (self.key, *self.anchors, self.key):
            router.read(x)
        self.assertEqual(router.read(self.query), original)
        self.assertEqual(router.read(self.query), RoleRouting(self.model).read(self.query))
