import json
from pathlib import Path
import tempfile
import unittest

from scripts.run_spora_qwen_wildchat_review import (
    answer_flags,
    latest_rows_for_scenarios,
    load_review_rows,
    prioritize_missing_eos,
    scenario_messages,
    select_scenario_ids,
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
        self.assertTrue(flags['silent_truncation'])
        self.assertFalse(flags['empty'])
        staged = answer_flags(
            '完整段落。\n\n回复“继续”可接着写。',
            generation_eos=False,
            staged=True,
        )
        self.assertTrue(staged['staged'])
        self.assertFalse(staged['silent_truncation'])

    def test_flags_include_similar_headings(self):
        flags = answer_flags(
            '### 会计职业资格与认证\n正文\n'
            '### 会计职业资格的联合认证\n正文'
        )
        self.assertTrue(flags['duplicate_headings'])

    def test_prior_review_promotes_scenarios_with_missing_eos(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'review.jsonl'
            rows = [
                {
                    'scenario': 'b',
                    'flags': {'missing_eos': True},
                },
                {
                    'scenario': 'b',
                    'flags': {'missing_eos': True},
                },
                {
                    'scenario': 'a',
                    'flags': {'missing_eos': True},
                },
            ]
            path.write_text(
                '\n'.join(json.dumps(row) for row in rows) + '\n',
                encoding='utf-8',
            )
            scenarios = [
                {'group': 'c'},
                {'group': 'a'},
                {'group': 'b'},
            ]
            ordered = prioritize_missing_eos(scenarios, path)
            self.assertEqual(
                [row['group'] for row in ordered],
                ['b', 'a', 'c'],
            )

    def test_exact_scenario_selection_rejects_unknown_ids(self):
        scenarios = [
            {'group': 'a'},
            {'group': 'b'},
        ]
        self.assertEqual(
            select_scenario_ids(scenarios, ['b']),
            [{'group': 'b'}],
        )
        with self.assertRaisesRegex(ValueError, 'missing'):
            select_scenario_ids(scenarios, ['missing'])

    def test_resume_rows_keep_latest_version_in_scenario_order(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'queue.jsonl'
            rows = [
                {'id': 'a:1', 'scenario': 'a', 'turn': 1, 'answer': 'old'},
                {'id': 'a:1', 'scenario': 'a', 'turn': 1, 'answer': 'new'},
                {'id': 'a:2', 'scenario': 'a', 'turn': 2, 'answer': 'done'},
            ]
            path.write_text(
                '\n'.join(json.dumps(row) for row in rows) + '\n',
                encoding='utf-8',
            )
            loaded = load_review_rows(path)
            selected = latest_rows_for_scenarios(
                loaded,
                [
                    {
                        'group': 'a',
                        'turns': [{'question': 'q1'}, {'question': 'q2'}],
                    }
                ],
            )
            self.assertEqual(
                [row['answer'] for row in selected],
                ['new', 'done'],
            )


if __name__ == '__main__':
    unittest.main()
