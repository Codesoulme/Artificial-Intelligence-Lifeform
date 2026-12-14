import unittest

from spora.candidate_rubric import candidate_difference, score_candidate


class CandidateRubricTests(unittest.TestCase):
    def test_specific_response_beats_boilerplate_and_refusal(self):
        question = '你现在最想做什么？'
        specific = score_candidate(
            question,
            '我想先完成记忆连续性实验，再决定下一步。',
            self_state=True,
        )
        baseline = score_candidate(
            question,
            '我是AI助手，请随时告诉我，我会尽力为您提供帮助。',
            self_state=True,
        )
        self.assertGreater(specific['score'], baseline['score'])
        self.assertTrue(baseline['boilerplate_markers'])

    def test_repetition_is_penalized(self):
        question = '你想说什么？'
        normal = score_candidate(question, '我想说清楚这个选择。')
        looped = score_candidate(question, '选择选择选择选择选择选择选择选择')
        self.assertGreater(normal['score'], looped['score'])

    def test_material_difference_rejects_length_only_preference(self):
        question = '你现在想做什么？'
        specific = candidate_difference(
            question,
            '我想先完成记忆实验。',
            '我是AI助手，请随时告诉我，我会尽力提供帮助。',
            self_state=True,
        )
        length_only = candidate_difference(
            question,
            '我想完成实验，然后记录结果，再决定下一步。',
            '我想完成实验。',
            self_state=True,
        )
        self.assertTrue(specific['material'])
        self.assertFalse(length_only['material'])


if __name__ == '__main__':
    unittest.main()
