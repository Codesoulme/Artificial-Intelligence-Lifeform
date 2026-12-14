import unittest

from scripts.generate_candidate_review_batch import generate


class CandidateReviewBatchTests(unittest.TestCase):
    def test_batch_uses_model_candidates_and_marks_pending_review(self):
        class Chat:
            free_history = []
            last_call = None

            def free_answer(self, question, **kwargs):
                self.last_call = kwargs
                return {
                    'candidates': ['a', 'b', 'c', 'd'],
                    'candidate_index': 1,
                }

        chat = Chat()
        events, rows = generate(
            chat,
            {
                'format': 'spora-candidate-review-questions-v1',
                'split': 'x',
                'category': 'self_state',
                'questions': ['你开心吗？'],
            },
            4,
            0.8,
        )
        self.assertEqual(rows[0]['selected_index'], 1)
        self.assertEqual(events[1]['label_source'], 'rubric_placeholder')
        self.assertEqual(events[1]['candidates'], ['a', 'b', 'c', 'd'])
        self.assertFalse(chat.last_call['record_experience'])
