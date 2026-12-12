import unittest

from scripts.spora_review_assistant import assess_review_row, review_rows


class ReviewAssistantTests(unittest.TestCase):
    def test_flags_loop_and_check_failures_without_approval(self):
        row = {
            'id': 'case:1',
            'answer': '够够够够够够',
            'automatic_passed': False,
            'required': ['完成'],
            'forbidden': ['够'],
        }
        assessed = assess_review_row(row)
        review = assessed['assistant_review']
        self.assertTrue(review['needs_closer_review'])
        self.assertIn('obvious_repetition', review['reasons'])
        self.assertIn('automatic_check_failed', review['reasons'])
        self.assertIn('missing_required:完成', review['reasons'])
        self.assertIn('contains_forbidden:够', review['reasons'])
        self.assertTrue(review['suggestion_only_not_manual_approval'])

    def test_clean_rows_are_still_not_manual_approval(self):
        result = review_rows([{
            'id': 'case:2',
            'answer': '完成。',
            'automatic_passed': True,
            'required': ['完成'],
            'forbidden': [],
        }])
        self.assertEqual(result['flagged'], 0)
        self.assertTrue(
            result['rows'][0]['assistant_review'][
                'suggestion_only_not_manual_approval'
            ]
        )


if __name__ == '__main__':
    unittest.main()
