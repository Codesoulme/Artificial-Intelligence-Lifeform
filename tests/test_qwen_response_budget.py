import unittest

from scripts.spora_qwen_chat import QwenSPORAChat
from spora.qwen_response_budget import (
    STAGED_NOTICE,
    generation_budget,
    merge_continuation,
    trim_incomplete,
)


class QwenResponseBudgetTests(unittest.TestCase):
    def test_question_type_selects_budget(self):
        self.assertEqual(generation_budget('你好。', 256), 256)
        self.assertEqual(generation_budget('请解释一下这个现象。', 256), 320)
        self.assertEqual(generation_budget('请写一篇2000字左右的完整论文。', 256), 512)

    def test_incomplete_answer_is_trimmed_to_a_sentence_boundary(self):
        answer = '第一句已经完成。第二句也完成了。第三句没有结束'
        self.assertEqual(
            trim_incomplete(answer),
            '第一句已经完成。第二句也完成了。',
        )

    def test_continuation_removes_exact_overlap(self):
        self.assertEqual(
            merge_continuation('前半句完成。后半句', '后半句继续完成。'),
            '前半句完成。后半句\n\n继续完成。',
        )
        self.assertIn('继续', STAGED_NOTICE)

    def test_chat_continuation_uses_staged_question_without_reloading_memory(self):
        chat = QwenSPORAChat.__new__(QwenSPORAChat)
        chat.staged = {
            'question': '请详细解释这个问题。',
            'answer': '第一段。',
        }
        chat.history = [
            {'role': 'user', 'content': '请详细解释这个问题。'},
            {'role': 'assistant', 'content': '第一段。'},
        ]
        calls = []

        def fake_generate(question, memory_read, **kwargs):
            calls.append((question, memory_read, kwargs))
            return {'answer': '第二段。', 'eos': True, 'limit': 320}

        chat._generate = fake_generate
        result = chat.turn('继续')
        self.assertEqual(result['answer'], '第二段。')
        self.assertEqual(result['full_answer'], '第一段。\n\n第二段。')
        self.assertFalse(result['staged'])
        self.assertEqual(calls[0][0], '继续')
        self.assertFalse(calls[0][1])
        self.assertEqual(calls[0][2]['original_question'], '请详细解释这个问题。')


if __name__ == '__main__':
    unittest.main()
