import unittest

import torch

from scripts import audit_spora_withdrawal_forecast as audit
from spora.research_independent_roles import IndependentRoles
from spora.research_role_withdrawal import Candidate, forecast, observe


class WithdrawalForecastTests(unittest.TestCase):
    def test_strict_future_distinguishes_empty_singleton_and_irrelevant_unit(self):
        a = Candidate('a', .8, 1)
        b = Candidate('b', .5, 2)
        self.assertEqual(forecast(0, .5, []).reachable, set())
        self.assertEqual(forecast(0, .5, [a]).reachable, {0})
        self.assertEqual(forecast(0, .5, [a, b]).reachable, {0, 1})
        equal = forecast(0, .5, [b])
        self.assertTrue(equal.near)
        self.assertIsNone(equal.minimum)
        self.assertIsNone(equal.winner)
        self.assertEqual(equal.reachable, {0})

    def test_stable_tie_and_minimum_not_just_second_best(self):
        rows = [Candidate('b', .9, 1), Candidate('a', .9, 1), Candidate('c', .7, 2)]
        view = forecast(0, .5, rows)
        self.assertTrue(view.tied)
        self.assertEqual((view.winner, view.after_winner, view.minimum), ('a', 1, 2))
        self.assertEqual(view.reachable, {0, 1, 2})
        self.assertEqual(view, forecast(0, .5, reversed(rows)))
        self.assertEqual(forecast(0, .5, rows[:2]).minimum, 2)

    def test_refresh_does_not_read_removed_bank(self):
        anchors, a, b = torch.eye(3)
        model = IndependentRoles(torch.zeros(3, 3), anchors[None], {'a': a, 'b': b})
        model.refresh({'b': (2, ('two',)), 'a': (1, ('one',))})
        query = (a + b) / 2**.5
        before = forecast(*observe(model, query))
        self.assertEqual((before.winner, before.after_winner, before.tied), ('a', 2, True))
        removed = model.units['a'][1]
        model.refresh({'b': (2, ('two',))})
        removed.values.fill_(float('nan'))
        after = forecast(*observe(model, query))
        self.assertEqual((after.current, after.winner, after.reachable), (2, 'b', {0}))
        model.refresh({})
        self.assertEqual(forecast(*observe(model, query)).reachable, set())

    def test_reject_duplicate_and_nonfinite(self):
        unit = Candidate('a', .5, 1)
        for rows in ([unit, unit], [Candidate('b', float('nan'), 1)]):
            with self.assertRaises(ValueError):
                forecast(0, .5, rows)

    def test_exhaustive_matches_proper_subsets_and_minimum_distance(self):
        actual = torch.tensor([[0, 2], [1, 2], [1, 2], [1, 1], [2, 2], [1, 2], [2, 1], [1, 2]])
        possible, minimum = audit.exhaustive(actual, 3)
        for i in range(8):
            children = [j for j in range(i) if j & i == j]
            for q in range(2):
                values = {int(actual[j, q]) for j in children}
                changes = [(i ^ j).bit_count() for j in children if actual[j, q] != actual[i, q]]
                self.assertEqual(int(possible[i, q]), sum(1 << v for v in values))
                self.assertEqual(int(minimum[i, q]), min(changes, default=-1))

    def test_change_is_not_correctness_and_corrupt_forecast_fails(self):
        states = torch.tensor([[[0, -1, 0, 0, -1, 0, 0, 0]]*3,
                               [[1, 0, 0, 1, 1, 1, 0, 0], [1, 0, 0, 1, 1, 1, 0, 0],
                                [0, -1, 0, 1, -1, 0, 0, 0]]], dtype=torch.int8)
        args = states[:, :, 0].long(), states[:, :, 1].long(), torch.tensor([0, 1, 2]), 1
        out = audit.evaluate(states, *args)
        self.assertEqual(out['changes'], dict(tp=2, fp=0, fn=0, tn=1))
        self.assertEqual(out['regression'], dict(tp=1, fp=1, fn=0, tn=1))
        self.assertEqual(out['next_wrong']['fn'], 1)
        self.assertEqual(out['repairs'], 1)
        states[1, 0, 2] = 1
        with self.assertRaisesRegex(ValueError, 'single-step'):
            audit.evaluate(states, *args)
