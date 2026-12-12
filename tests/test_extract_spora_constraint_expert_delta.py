import unittest

from scripts.extract_spora_constraint_expert_delta import FORMAT, LAYERS


class ConstraintExpertDeltaTests(unittest.TestCase):
    def test_expected_scope(self):
        self.assertEqual(FORMAT, 'spora-constraint-expert-delta-v1')
        self.assertEqual(len(LAYERS), 19)
        self.assertEqual(tuple(sorted(LAYERS)), LAYERS)
        self.assertNotIn(22, LAYERS)
        self.assertNotIn(24, LAYERS)
        self.assertNotIn(27, LAYERS)


if __name__ == '__main__':
    unittest.main()
