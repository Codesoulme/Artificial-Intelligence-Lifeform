import unittest

from scripts.deepseek_spora_joint_duconv_audit import convert


class JointDuconvAuditTests(unittest.TestCase):
    def test_rejects_ambiguous_single_and_preserves_multiple_group(self):
        rows = convert([{'text': '小李和小周', 'reviewed_group': 'multiple', 'subject': None}])
        self.assertEqual(rows[0]['group'], 'multiple')
        self.assertEqual(rows[0]['spans'], [])
        with self.assertRaises(ValueError):
            convert([{'text': '小李问小李', 'reviewed_group': 'single', 'subject': '小李'}])


if __name__ == '__main__':
    unittest.main()
