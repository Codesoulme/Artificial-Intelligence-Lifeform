import unittest

from scripts.audit_candidate_semantic_categories import aggregate


class CandidateSemanticCategoryTests(unittest.TestCase):
    def test_aggregates_cv_rows_by_category(self):
        cross = {
            'reports': [{
                'rows': [
                    {'experience_id': 'a', 'passed': True},
                    {'experience_id': 'b', 'passed': False},
                    {'experience_id': 'c', 'passed': True},
                ],
            }],
        }
        result = aggregate(cross, {
            'a': 'self_state',
            'b': 'self_state',
            'c': 'agency_choice',
        })
        self.assertEqual(result['self_state']['accuracy'], 0.5)
        self.assertEqual(result['agency_choice']['accuracy'], 1.0)


if __name__ == '__main__':
    unittest.main()
