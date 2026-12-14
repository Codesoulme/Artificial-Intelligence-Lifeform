import json
from pathlib import Path
import tempfile
import unittest

from scripts.train_deepseek_qwen_free_adapter import load_rows, render_prompt


class DeepSeekFreeAdapterDataTests(unittest.TestCase):
    def test_rows_group_by_scenario_and_closed_think_prompt(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'rows.jsonl'
            rows = [
                {
                    'scenario': 'b',
                    'turn': 2,
                    'question': 'q2',
                    'answer': 'a2',
                },
                {
                    'scenario': 'a',
                    'turn': 1,
                    'question': 'q1',
                    'answer': 'a1',
                },
                {
                    'scenario': 'b',
                    'turn': 1,
                    'question': 'q1',
                    'answer': 'a1',
                },
            ]
            path.write_text(
                '\n'.join(json.dumps(row) for row in rows) + '\n',
                encoding='utf-8',
            )
            grouped = load_rows(path)
            self.assertEqual(
                [[row['turn'] for row in group] for group in grouped],
                [[1], [1, 2]],
            )

        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                return '<think>\nassistant'

        prompt = render_prompt(Tokenizer(), [], '你好')
        self.assertTrue(prompt.endswith('</think>\n\n'))


if __name__ == '__main__':
    unittest.main()
