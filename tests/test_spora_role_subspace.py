import unittest

import torch
from torch.nn.functional import normalize

from scripts.audit_spora_role_contrasts import diagnostics, energy
from spora.research_independent_roles import IndependentRoles
from spora.research_role_subspace import ProjectedRoles, TopicSpace


class ContrastTests(unittest.TestCase):
    def test_ordering_does_not_require_a_decision_change(self):
        scores = torch.tensor([[[[5., 1., 0.], [4., 2., 0.], [4., 1., 3.]]]]).repeat(4, 2, 1, 1)
        scores[0, 1, 1] = scores[0, 1, 0]
        scores[1, 1, 2, 2] = 0.
        self.assertTrue((scores.argmax(-1) == 0).all())
        result = diagnostics(scores)
        self.assertEqual((result['ordered'], result['tied'], result['four_topics']), (7, 1, 1))
        self.assertEqual(result['unknown_ordered'], 7)

    def test_topic_pairs_do_not_mix_with_role_pairs(self):
        topics = torch.tensor([0., 2., 10., 13.])[:, None, None, None]
        roles = torch.tensor([0., 1., 20.])[None, None, :, None]
        self.assertEqual(energy(topics + roles), dict(role=1., familiar=4., unseen=9.))


class TopicTests(unittest.TestCase):
    def setUp(self):
        e = torch.eye(20)
        self.e = e
        self.pairs = normalize(e[:12, None] + e[14:18], dim=-1)
        self.space = TopicSpace(self.pairs)
        self.base = torch.zeros(20, 3)
        self.model = IndependentRoles(self.base, e[:12], {'unit': e[12]})
        self.model.refresh({'unit': (1, (('review', 'note'),))})

    def test_topic_change_removed_role_difference_preserved(self):
        clean = self.space.remove(self.pairs)
        torch.testing.assert_close(clean[:, :1].expand_as(clean), clean)
        self.assertFalse(torch.allclose(clean[0, 0], clean[1, 0]))
        torch.testing.assert_close(clean, self.space.remove(clean))
        torch.testing.assert_close(clean.norm(dim=-1), torch.ones(12, 4, dtype=torch.double))

    def test_fixed_shuffle_does_not_consume_global_rng(self):
        initial = torch.random.get_rng_state()
        first = TopicSpace(self.pairs, shuffle=True)
        second = TopicSpace(self.pairs, shuffle=True)
        self.assertTrue(torch.equal(initial, torch.random.get_rng_state()))
        torch.testing.assert_close(first.basis, second.basis)
        torch.testing.assert_close(first.center, self.space.center)

    def test_degenerate_and_nonfinite_are_rejected(self):
        for value in (torch.ones(3, 4, 8), torch.zeros(2, 1, 8), torch.full((4, 3, 8), torch.nan)):
            with self.assertRaises(ValueError):
                TopicSpace(value)
        with self.assertRaises(ValueError):
            self.space.remove(torch.full((20,), torch.nan))

    def test_search_and_residual_are_separate(self):
        router = ProjectedRoles(self.model, self.space)
        bank = self.model.units['unit'][1]
        original = bank.values.clone()
        for x in (self.e[12], normalize(self.e[12]+self.e[14], dim=0), *self.e[:12]):
            parent, outcomes = router.read(x)
            self.assertEqual(parent, int((x @ self.base).argmax()))
            self.assertEqual(outcomes['local'][2], outcomes['residual'][2])
            self.assertEqual(outcomes['search'][2], outcomes['both'][2])
            for method, (pred, _, key) in outcomes.items():
                v = x if method in ('search', 'local') else self.space.remove(x).float()
                expected = int((x @ self.base + bank.read(v)).argmax()) if key else parent
                self.assertEqual(pred, expected)
        self.assertTrue(torch.equal(original, bank.values))

    def test_expired_read_and_recovery(self):
        router = ProjectedRoles(self.model, self.space)
        self.model.refresh({})
        with self.assertRaises(ValueError):
            router.read(self.e[12])
        parent, outcomes = ProjectedRoles(self.model, self.space).read(self.e[12])
        self.assertTrue(all(o == (parent, parent, None) for o in outcomes.values()))
