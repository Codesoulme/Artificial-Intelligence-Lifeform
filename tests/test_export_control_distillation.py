import unittest

from scripts.export_spora_control_distillation import (
    scenario_category,
    scenario_variant,
)


class ExportControlDistillationTests(unittest.TestCase):
    def test_category_and_variant_are_explicit(self):
        self.assertEqual(scenario_category('unknown_1'), 'unknown')
        self.assertEqual(scenario_category('arithmetic_5'), 'arithmetic')
        self.assertEqual(scenario_variant('unknown_1'), 1)
        self.assertEqual(scenario_variant('arithmetic_5'), 5)
        with self.assertRaises(ValueError):
            scenario_category('missing_1')


if __name__ == '__main__':
    unittest.main()
