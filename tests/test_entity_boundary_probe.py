import unittest

from scripts.deepseek_spora_entity_boundary_probe import expand


class EntityBoundaryProbeTests(unittest.TestCase):
    def test_expansion_requires_a_high_confidence_core(self):
        self.assertEqual(expand([0.2, 0.65, 0.95, 0.6, 0.1], 0.9, 0.5), [[1, 2, 3]])
        self.assertEqual(expand([0.6, 0.7, 0.1, 0.95], 0.9, 0.5), [[3]])
        self.assertEqual(expand([0.1, 0.8, 0.1], 0.9, 0.5), [])

    def test_rejects_invalid_thresholds(self):
        for high, low in ((0.5, 0.6), (1.1, 0.2), (0.5, -0.1)):
            with self.assertRaises(ValueError):
                expand([0.8], high, low)


if __name__ == '__main__':
    unittest.main()
