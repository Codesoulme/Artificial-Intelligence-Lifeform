import unittest

from scripts.deepseek_spora_runtime_natural_replay import check_disjoint


class RuntimeNaturalReplayTests(unittest.TestCase):
    def test_training_text_overlap_and_duplicates_are_rejected(self):
        check_disjoint([{'text': 'one'}, {'text': 'two'}], [{'text': 'three'}])
        with self.assertRaisesRegex(ValueError, 'overlap'):
            check_disjoint([{'text': 'one'}], [{'text': 'one'}])
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            check_disjoint([{'text': 'one'}, {'text': 'one'}], [{'text': 'two'}])


if __name__ == '__main__':
    unittest.main()
