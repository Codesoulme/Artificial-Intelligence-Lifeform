import unittest

from scripts.deepseek_spora_near_name_duconv_audit import boundary_error, convert


class NearNameDuconvAuditTests(unittest.TestCase):
    def test_boundary_error_categories(self):
        self.assertEqual(boundary_error(None, '小林月'), 'abstained')
        self.assertEqual(boundary_error('小林月', '小林月'), 'exact')
        self.assertEqual(boundary_error('小林', '小林月'), 'partial')
        self.assertEqual(boundary_error('小林月说', '小林月'), 'overextended')
        self.assertEqual(boundary_error('小张', '小林月'), 'other')

    def test_single_span_and_multiple_abstain_labels(self):
        rows = convert([{'group': 'single', 'spans': [(2, 4)]},
                        {'group': 'multiple', 'spans': [(0, 2), (4, 6)]}])
        self.assertEqual((rows[0]['left'], rows[0]['right']), (2, 4))
        self.assertIsNone(rows[1]['label'])
        with self.assertRaises(ValueError):
            convert([{'group': 'single', 'spans': []}])


if __name__ == '__main__':
    unittest.main()
