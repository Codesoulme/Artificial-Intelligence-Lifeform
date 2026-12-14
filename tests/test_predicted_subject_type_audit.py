import unittest

from scripts.deepseek_spora_predicted_subject_type_audit import summarize


class PredictedSubjectTypeAuditTests(unittest.TestCase):
    def test_type_match_without_span_match_is_not_complete_success(self):
        rows = [{'label': 0, 'gold_representable': True, 'predicted_span_available': True,
                 'predicted_span_exact': False, 'predicted_type_correct': True,
                 'predicted_span_and_type_correct': False, 'oracle_type_correct': True}]
        result = summarize(rows)['nonperson']
        self.assertEqual(result['predicted_type_correct'], 1)
        self.assertEqual(result['predicted_span_and_type_correct'], 0)


if __name__ == '__main__':
    unittest.main()
