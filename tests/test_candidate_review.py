import unittest

from scripts.apply_candidate_review import apply_review


class CandidateReviewTests(unittest.TestCase):
    def test_review_replaces_selection_and_preserves_rubric_index(self):
        events = [
            {
                'kind': 'value_experience',
                'id': 'e1',
                'answer': 'a',
            },
            {
                'kind': 'candidate_choice',
                'experience_id': 'e1',
                'candidates': ['a', 'b', 'c'],
                'selected_index': 0,
                'selected_text': 'a',
            },
        ]
        review = {
            'format': 'spora-candidate-review-v1',
            'train': {
                'e1': {
                    'selected_index': 2,
                    'reason': 'better_response',
                    'acceptable': True,
                },
            },
        }
        output = apply_review(events, review, 'train')
        self.assertEqual(output[0]['answer'], 'c')
        self.assertEqual(output[0]['rubric_answer'], 'a')
        self.assertEqual(output[1]['selected_index'], 2)
        self.assertEqual(output[1]['selected_text'], 'c')
        self.assertEqual(output[1]['rubric_selected_index'], 0)
        self.assertEqual(output[1]['label_source'], 'project_review_v1')
        self.assertEqual(
            output[1]['rationale_text'],
            '这次选择更贴近问题，也更少依赖固定套话',
        )
        self.assertEqual(
            output[0]['choice_rationale_text'],
            output[1]['rationale_text'],
        )
        self.assertTrue(output[0]['acceptable'])
        self.assertTrue(output[1]['acceptable'])

    def test_external_review_split_can_be_applied(self):
        events = [{
            'kind': 'candidate_choice',
            'experience_id': 'x1',
            'candidates': ['a', 'b'],
            'selected_index': 0,
            'selected_text': 'a',
        }]
        review = {
            'format': 'spora-candidate-review-v1',
            'self_state_external': {
                'x1': {
                    'selected_index': 1,
                    'reason': 'external',
                },
            },
        }
        output = apply_review(events, review, 'self_state_external')
        self.assertEqual(output[0]['selected_index'], 1)


if __name__ == '__main__':
    unittest.main()
