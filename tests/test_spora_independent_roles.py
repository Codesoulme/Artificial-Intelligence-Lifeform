import unittest

import torch
from torch.nn.functional import normalize

from spora.research_independent_roles import IndependentRoles
from spora.research_owner_learning import LocalRoles


class IndependentRolesTests(unittest.TestCase):
    def setUp(self):
        self.base = torch.zeros(6, 3)
        self.anchors = torch.eye(6)[:3]
        self.features = {'a': torch.eye(6)[3], 'b': torch.eye(6)[4], 'protected': torch.eye(6)[0]}
        self.fit = IndependentRoles(self.base, self.anchors, self.features)
        self.a = (1, (('permit-a', 'note-a'),))
        self.b = (2, (('permit-b', 'note-b'),))

    def test_singleton_matches_original_solve_on_and_off_support(self):
        support = {'a': self.a}
        self.fit.refresh(support)
        joint = LocalRoles(self.base, self.anchors, self.features, support)
        for x in (*torch.eye(6), normalize(torch.tensor([.1, 0., 0., .8, .3, 0.]), dim=0)):
            result = self.fit.read(x)
            reference = joint.read(x)
            self.assertEqual(result['single'], reference['local'])
            self.assertEqual(result['blend'], reference['local'])
            self.assertEqual(result['selected'], reference['nearest_key'])

    def test_frontier_changes_only_the_affected_unit(self):
        self.fit.refresh({'a': self.a})
        original = self.fit.units['a']
        self.fit.refresh({'b': self.b, 'a': self.a})
        self.assertIs(self.fit.units['a'], original)
        second = self.fit.units['b']
        self.fit.refresh({'b': self.b, 'a': (1, (('renewed', 'same-value'),))})
        self.assertIsNot(self.fit.units['a'], original)
        self.assertTrue(torch.equal(self.fit.units['a'][1].values, original[1].values))
        self.assertIs(self.fit.units['b'], second)
        self.fit.refresh({'b': self.b})
        self.assertIs(self.fit.units['b'], second)
        self.assertEqual(self.fit.read(self.features['a'])['single'], 0)
        self.fit.refresh({})
        self.assertIsNone(self.fit.keys)
        self.assertEqual(self.fit.read(self.features['b']), dict(single=0, blend=0, selected=None))

    def test_ties_use_stable_order_and_blend_uses_both_directions(self):
        x = normalize(self.features['a']+self.features['b'], dim=0)
        self.fit.refresh({'b': self.b, 'a': self.a})
        self.assertEqual(self.fit.read(x)['selected'], 'a')
        self.assertEqual(self.fit.read(x)['single'], 1)
        self.fit.refresh({'a': self.a, 'b': self.b})
        self.assertEqual(self.fit.read(x)['selected'], 'a')
        self.fit.refresh({'a': self.a, 'b': (0, self.b[1])})
        self.assertEqual(self.fit.read(x), dict(single=1, blend=0, selected='a'))

    def test_invalid_refresh_does_not_apply_a_partial_bank(self):
        self.fit.refresh({'a': self.a})
        original = self.fit.units
        for bad in ({'b': self.b, 'protected': self.a}, {'b': (True, self.b[1])}, {'a': (1, ())}):
            with self.assertRaises(ValueError):
                self.fit.refresh(bad)
            self.assertIs(self.fit.units, original)

    def test_frozen_inputs_and_invalid_queries(self):
        self.features['a'].zero_()
        self.base.fill_(100)
        self.anchors.fill_(100)
        self.fit.refresh({'a': self.a})
        self.assertEqual(self.fit.read(torch.eye(6)[3])['blend'], 1)
        for vector in (torch.zeros(6), torch.ones(3), torch.full((6,), float('nan'))):
            with self.assertRaises(ValueError):
                self.fit.read(vector)
