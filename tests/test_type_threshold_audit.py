import unittest

from scripts.deepseek_spora_type_threshold_audit import analyze


def row(score, correct=False, false=False):
    return {'observed': {'person_probability': score},
            'score': {'correct_current_write': correct, 'false_history_recorded': false}}


class TypeThresholdAuditTests(unittest.TestCase):
    def test_equal_score_cannot_separate_with_inclusive_threshold(self):
        result = analyze([row(.7, correct=True), row(.7, false=True)])
        self.assertFalse(result['single_threshold_can_preserve_all_correct_and_block_all_false'])
        self.assertEqual(result['recorded_correct_lost_if_block_all_false'], 1)

    def test_separable_and_invalid(self):
        self.assertTrue(analyze([row(.8, correct=True), row(.7, false=True)])
                        ['single_threshold_can_preserve_all_correct_and_block_all_false'])
        with self.assertRaises(ValueError):
            analyze([row(float('nan'), correct=True), row(.7, false=True)])


if __name__ == '__main__':
    unittest.main()
