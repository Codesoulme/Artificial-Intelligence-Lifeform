import unittest

from scripts.deepseek_spora_joint_span_dialogue_audit import CASES, prepare


class JointSpanDialogueAuditTests(unittest.TestCase):
    def test_annotations_are_ordered_and_consistent(self):
        rows = prepare(CASES)
        self.assertEqual(len(rows), 28)
        for row in rows:
            self.assertEqual(len(row['spans']), {'single': 1, 'multiple': len(row['spans']), 'none': 0}[row['group']])
        repeated = rows[19]
        self.assertNotEqual(repeated['spans'][0], repeated['spans'][1])

    def test_invalid_order_or_group_rejected(self):
        with self.assertRaises(ValueError):
            prepare([('single', '没有名字', ('不存在',))])
        with self.assertRaises(ValueError):
            prepare([('none', '小林来了', ('小林',))])


if __name__ == '__main__':
    unittest.main()
