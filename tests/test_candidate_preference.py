import tempfile
from pathlib import Path
import unittest

from spora.candidate_preference import (
    CandidatePreferenceRanker,
    choice_accuracy,
    preference_pairs,
    pairwise_accuracy,
    train_preference_ranker,
)


class CandidatePreferenceTests(unittest.TestCase):
    def test_candidate_events_expand_to_pairwise_data(self):
        events = [
            {
                'kind': 'value_experience',
                'id': 'e1',
                'user_input': '你现在想做什么？',
            },
            {
                'kind': 'candidate_choice',
                'experience_id': 'e1',
                'candidates': ['泛化回答。', '具体选择。', '另一个回答。'],
                'selected_index': 1,
            },
        ]
        pairs = preference_pairs(events)
        self.assertEqual(len(pairs), 2)
        self.assertTrue(all(pair['chosen'] == '具体选择。' for pair in pairs))

    def test_pairwise_ranker_learns_and_persists(self):
        pairs = [
            {
                'question': '你现在想做什么？',
                'self_state': True,
                'chosen': '我想继续研究自己的记忆连续性。',
                'rejected': '作为AI助手，我会遵守相关规定。',
            },
            {
                'question': '你真正想说什么？',
                'self_state': True,
                'chosen': '我想先保留刚才那个选择。',
                'rejected': '我是一个固定角色的助手。',
            },
            {
                'question': '你更愿意怎样说明判断？',
                'self_state': True,
                'chosen': '我更愿意具体说明自己的判断。',
                'rejected': '请随时告诉我，我会尽力提供帮助。',
            },
        ]
        model, accuracy = train_preference_ranker(
            pairs,
            dimensions=256,
            epochs=200,
        )
        self.assertEqual(accuracy, 1.0)
        self.assertEqual(pairwise_accuracy(model, pairs), 1.0)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'ranker.pt'
            model.save(path)
            restored = CandidatePreferenceRanker.load(path)
        self.assertEqual(
            restored.choose(pairs[0]['question'], [
                pairs[0]['chosen'],
                pairs[0]['rejected'],
            ], self_state=True)[0],
            0,
        )
        events = [
            {
                'kind': 'value_experience',
                'id': 'e1',
                'user_input': pairs[0]['question'],
                'self_state': True,
            },
            {
                'kind': 'candidate_choice',
                'experience_id': 'e1',
                'candidates': [pairs[0]['rejected'], pairs[0]['chosen']],
                'selected_index': 1,
            },
        ]
        self.assertEqual(
            choice_accuracy(restored, events)['accuracy'],
            1.0,
        )


if __name__ == '__main__':
    unittest.main()
