import unittest
from fractions import Fraction
from itertools import product

from scripts.audit_spora_role_mixtures import margin, score


class MixtureTests(unittest.TestCase):
    def test_opposing_errors_can_mix_into_correct_prediction(self):
        rows = [(3, 0, 2), (0, 3, 2)]
        self.assertFalse(score(rows, 2)['single'])
        self.assertEqual(margin(rows, 2), (Fraction(1, 2), True))

    def test_disagreement_without_a_feasible_mixture(self):
        result = score([(3, 0, 1), (0, 3, 1)], 2)
        self.assertFalse(result['shared_blocker'])
        self.assertFalse(result['mixture'])
        self.assertTrue(score([(2, 1, 1), (3, 4, 2)], 2)['shared_blocker'])

    def test_ties_respect_class_order_at_endpoint_and_inside(self):
        self.assertEqual(margin([(1, 1, 0)], 1), (0, False))
        self.assertEqual(margin([(0, 1, 1)], 1), (0, True))
        self.assertEqual(margin([(1, 2, 0), (1, 0, 2)], 0), (0, True))
        self.assertEqual(margin([(2, 1, 0), (0, 1, 2)], 1), (0, False))

    def test_narrow_feasible_interval_and_duplicate_reader(self):
        rows = [(4, 0, 3), (4, 0, 3), (0, 8, 2.0000001)]
        self.assertTrue(score(rows, 2)['mixture'])
        self.assertEqual(margin(rows, 2), margin(rows[::-1], 2))

    def test_binary_endpoints_match_exact_grid(self):
        # For binary scores all class crossings occur at endpoints or the midpoint.
        for a, b in product(product(range(2), repeat=3), repeat=2):
            middle = [x+y for x, y in zip(a, b)]
            reachable = {max(range(3), key=r.__getitem__) for r in [a, b, middle]}
            for y in range(3):
                self.assertEqual(margin([a, b], y)[1], y in reachable)

    def test_invalid_inputs(self):
        for rows, target in [([], 1), ([(1, 2)], 0), ([(1, 2, 3)], 3)]:
            with self.assertRaises(ValueError):
                margin(rows, target)
