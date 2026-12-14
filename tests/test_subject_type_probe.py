import unittest

from scripts.deepseek_spora_subject_type_probe import EVAL_NAMES, TRAIN_NAMES, make_rows


class SubjectTypeProbeTests(unittest.TestCase):
    def test_groups_are_balanced_and_names_disjoint(self):
        groups = make_rows()
        self.assertFalse(set(TRAIN_NAMES) & set(EVAL_NAMES))
        for group in ('train', 'eval'):
            rows = groups[group]
            self.assertEqual(sum(row['label'] for row in rows), len(rows) // 2)
        self.assertEqual(len(groups['stress']), 6)


if __name__ == '__main__':
    unittest.main()
