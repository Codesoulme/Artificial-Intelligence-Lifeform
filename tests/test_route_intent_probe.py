import unittest

from scripts.deepseek_spora_route_intent_probe import examples, zero_false_accept_threshold


class RouteIntentProbeTests(unittest.TestCase):
    def test_calibration_threshold_excludes_equal_maximum(self):
        threshold = zero_false_accept_threshold([0.2, 0.8, 0.8])
        self.assertGreater(threshold, 0.8)
        self.assertFalse(any(value >= threshold for value in [0.2, 0.8, 0.8]))

    def test_rejects_invalid_calibration_and_duplicate_examples(self):
        for values in ([], [float('nan')], [-0.1], [1.1]):
            with self.assertRaises(ValueError):
                zero_false_accept_threshold(values)
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            examples(('name',), ('{n}?',), ('{n}?',))


if __name__ == '__main__':
    unittest.main()
