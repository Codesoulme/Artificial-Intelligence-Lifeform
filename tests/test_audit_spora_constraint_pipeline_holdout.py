import unittest


class ConstraintPipelineHoldoutTests(unittest.TestCase):
    def test_module_imports(self):
        from scripts.audit_spora_constraint_pipeline_holdout import initial_state
        self.assertIsNotNone(initial_state)


if __name__ == '__main__':
    unittest.main()
