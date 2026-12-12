import unittest

from scripts.run_spora_qwen_wildchat_review import (
    answer_flags,
    scenario_messages,
    valid_groups,
)


class WildChatReviewTests(unittest.TestCase):
    def test_duplicate_windows_keep_the_longest_group(self):
        groups = {
            'same': {
                'group': 'same',
                'messages': [
                    {'role': 'user', 'content': '短窗口'},
                    {'role': 'assistant', 'content': '回答'},
                ],
            }
        }
        longer = {
            'group': 'same',
            'messages': [
                {'role': 'user', 'content': '第一问'},
                {'role': 'assistant', 'content': '第一答'},
                {'role': 'user', 'content': '第二问'},
                {'role': 'assistant', 'content': '第二答'},
            ],
        }
        groups['same'] = longer
        self.assertEqual(valid_groups(groups)[0]['messages'], longer['messages'])

    def test_scenario_messages_align_user_turns_with_reference_answers(self):
        rows = scenario_messages([
            {'role': 'user', 'content': '第一问'},
            {'role': 'assistant', 'content': '第一答'},
            {'role': 'user', 'content': '第二问'},
            {'role': 'assistant', 'content': '第二答'},
        ])
        self.assertEqual(
            rows,
            [
                {'question': '第一问', 'reference_answer': '第一答'},
                {'question': '第二问', 'reference_answer': '第二答'},
            ],
        )

    def test_flags_distinguish_missing_eos_from_empty_text(self):
        flags = answer_flags(
            '这是一段没有结束标记的回答',
            generation_eos=False,
        )
        self.assertTrue(flags['missing_eos'])
        self.assertFalse(flags['empty'])


if __name__ == '__main__':
    unittest.main()
