import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace

from scripts.train_spora_open_chat_residual import behavior_rows


class ResidualTrainingDataTests(unittest.TestCase):
    def test_multiturn_rejected_answer_uses_same_full_prompt(self):
        tokenizer = SimpleNamespace(
            eos_token_id=999,
            apply_chat_template=lambda messages, **_kwargs: (
                '|'.join(f"{message['role']}:{message['content']}" for message in messages)
                + '|<think>\n'
            ),
            encode=lambda text, **_kwargs: [ord(character) for character in text],
        )
        payload = {
            'examples': [{
                'category': 'item',
                'messages': [
                    {'role': 'user', 'content': '先放在桌上。'},
                    {'role': 'assistant', 'content': '记住了。'},
                    {'role': 'user', 'content': '后来拿到车里。现在在哪？'},
                    {'role': 'assistant', 'content': '车里。'},
                ],
                'rejected_answer': '桌上。',
            }]
        }
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'data.json'
            path.write_text(json.dumps(payload, ensure_ascii=False), encoding='utf-8')
            rows = behavior_rows([path], tokenizer)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['category'], 'item')
        self.assertEqual(rows[0]['prompt'][:1], [ord('u')])
        self.assertIn(999, rows[0]['target'])
        self.assertIn(999, rows[0]['rejected_target'])


if __name__ == '__main__':
    unittest.main()
