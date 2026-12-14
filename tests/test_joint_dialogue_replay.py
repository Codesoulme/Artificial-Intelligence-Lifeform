import unittest

from scripts.deepseek_spora_joint_dialogue_replay import synthetic_rows


class JointDialogueReplayTests(unittest.TestCase):
    def test_generated_rows_are_unique_and_separated_from_audit(self):
        rows = synthetic_rows()
        self.assertEqual(len(rows), 108)
        self.assertEqual(sum(row['group'] == 'single' for row in rows), 60)
        self.assertEqual(sum(row['group'] == 'multiple' for row in rows), 36)
        self.assertEqual(sum(row['group'] == 'none' for row in rows), 12)


if __name__ == '__main__':
    unittest.main()
