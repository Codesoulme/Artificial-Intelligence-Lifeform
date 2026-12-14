import unittest

from scripts.compare_candidate_batches import audit


class CandidateBatchComparisonTests(unittest.TestCase):
    def test_candidate_batch_metrics(self):
        events = [
            {
                'kind': 'value_experience',
                'id': 'e1',
                'user_input': '你现在想做什么？',
            },
            {
                'kind': 'candidate_choice',
                'experience_id': 'e1',
                'candidates': [
                    '我是AI助手，请随时告诉我。',
                    '我想继续实验。',
                ],
            },
        ]
        report = audit(events)
        self.assertEqual(report['candidates'], 2)
        self.assertEqual(report['assistant_boilerplate_rate'], 0.5)
        self.assertEqual(report['mean_unique_candidates_per_question'], 2)
