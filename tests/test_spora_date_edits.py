import unittest

from scripts import audit_spora_date_edits as edits

torch = edits.torch


class DateEditTests(unittest.TestCase):
    def test_repeat_window_loses_only_revoked_evidence(self):
        entries = {0: [('x', 1, 0)], 1: [('x', 1, 0), ('y', 0, 0)], 2: [('x', 0, 0)]}
        self.assertEqual(edits.corrections(entries, [1, 0]), {'x': (1, [0, 1])})
        self.assertEqual(edits.corrections(entries, [1]), {'x': (1, [1])})
        self.assertEqual(edits.corrections(entries, []), {})
        with self.assertRaises(ValueError):
            edits.corrections(entries, [1, 2])

    def test_head_matches_frozen_binary_fit(self):
        x = torch.eye(8).reshape(4, 2, 8)
        labels = list(edits.trial.ROLES)
        _, ref = edits.trial.classify(x, labels, [0, 1], 2, True)
        center, _, head = edits.seed_head(x[:2].flatten(0, 1), [0, 1, 1, 0])
        self.assertEqual(ref, dict(center=edits.digest(center), weights=edits.digest(head)))

    def test_binary_votes_tie_and_rollback(self):
        x = torch.eye(4)
        q = torch.stack((x[0], x[1], edits.F.normalize(x[0]+x[1], dim=0), x[1]))
        base = torch.zeros(4, 3)
        base[0] = torch.tensor([-2., -1., 0.])
        m = edits.research_independent_roles.IndependentRoles(base, x[:1], {'x': x[1]})
        windows = ['a', 'x', 'tie', 'other']
        prior = edits.snapshot(m, q, windows)
        m.refresh({'x': (1, [1])})
        new = edits.snapshot(m, q, windows)
        self.assertEqual(new['chosen'], [-1, 0, -1, 0])
        self.assertEqual(new['predictions']['local'], [[1, 1], [1, 1]])
        self.assertEqual(new['predictions']['exact'], [[1, 1], [1, 0]])
        self.assertEqual(new['anchor_drift'], 0.)
        m.refresh({})
        self.assertEqual(prior, edits.snapshot(m, q, windows))

    def test_flat_accuracy_can_hide_losses(self):
        self.assertEqual(edits.compare([True, False], [False, True]),
                         dict(total=2, correct=1, gained=1, lost=1))
