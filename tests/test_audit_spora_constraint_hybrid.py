import unittest


class HybridAuditTests(unittest.TestCase):
    def test_module_imports(self):
        from scripts.audit_spora_constraint_hybrid import audit
        self.assertTrue(callable(audit))


if __name__ == '__main__':
    unittest.main()
