import unittest

from scripts.deepseek_spora_nil_write_audit import cases


class NilWriteAuditTests(unittest.TestCase):
    def test_known_and_ambiguous_cases_are_separately_labeled(self):
        rows = cases()
        self.assertEqual(len(rows), 13)
        self.assertEqual(sum(row['group'] == 'unseen' for row in rows), 3)
        self.assertEqual(sum(row['group'] == 'nonperson' for row in rows), 3)
        self.assertTrue(all(row['index'] is None for row in rows if row['group'] in
                            ('unseen', 'nonperson', 'homonym', 'alias')))


if __name__ == '__main__':
    unittest.main()
