import json
from pathlib import Path
import tempfile
import unittest

import torch

from scripts.train_deepseek_grounded_adapter import (
    build_final_prompts,
    build_samples,
    closed_think_prompt,
    initialize_projection_adapters,
    load_conversations,
    parse_targets,
)


class GroundedAdapterDataTests(unittest.TestCase):
    def test_grounded_and_lesson_payloads_load_without_overlap(self):
        with tempfile.TemporaryDirectory() as root:
            grounded = Path(root) / 'grounded.json'
            grounded.write_text(json.dumps({
                'examples': [{
                    'category': 'item',
                    'messages': [
                        {'role': 'user', 'content': '杯子在哪里？'},
                        {'role': 'assistant', 'content': '桌上。'},
                    ],
                }],
            }, ensure_ascii=False), encoding='utf-8')
            lessons = Path(root) / 'lessons.json'
            lessons.write_text(json.dumps({
                'training': [[
                    ['你好。', '你好。'],
                    ['继续。', '请说。'],
                ]],
            }, ensure_ascii=False), encoding='utf-8')
            self.assertEqual(
                load_conversations(grounded)[0]['category'],
                'item',
            )
            self.assertEqual(
                len(load_conversations(lessons)[0]['messages']),
                4,
            )

    def test_jsonl_replay_is_limited_and_marked(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'replay.jsonl'
            rows = [
                {
                    'messages': [
                        {'role': 'user', 'content': f'问题{i}？'},
                        {'role': 'assistant', 'content': f'回答{i}。'},
                    ],
                }
                for i in range(4)
            ]
            path.write_text(
                '\n'.join(json.dumps(row, ensure_ascii=False) for row in rows),
                encoding='utf-8',
            )
            loaded = load_conversations(
                path,
                'broad_replay',
                max_conversations=2,
            )
        self.assertEqual(len(loaded), 2)
        self.assertEqual(loaded[0]['source_group'], 'broad_replay')

    def test_projection_targets_are_parsed(self):
        self.assertEqual(
            parse_targets('self_attn.o_proj, mlp.down_proj'),
            ['self_attn.o_proj', 'mlp.down_proj'],
        )

    def test_closed_think_and_eos_targets_are_built(self):
        class Tokenizer:
            eos_token = '<eos>'
            eos_token_id = 3
            pad_token_id = 0

            def apply_chat_template(self, messages, **kwargs):
                return '<think>\nassistant'

            def __call__(self, text, return_tensors=None, add_special_tokens=False):
                return {'input_ids': torch.tensor([[len(text), 1]])}

        tokenizer = Tokenizer()
        self.assertTrue(
            closed_think_prompt(tokenizer, []).endswith('</think>\n\n')
        )
        conversations = [{
            'id': 'a',
            'category': 'item',
            'messages': [
                {'role': 'user', 'content': '杯子在哪里？'},
                {'role': 'assistant', 'content': '桌上。'},
            ],
        }]
        samples, skipped = build_samples(conversations, tokenizer)
        self.assertEqual(skipped, 0)
        self.assertEqual(samples[0]['answer_ids'].numel(), 2)
        prompts = build_final_prompts(conversations, tokenizer)
        self.assertEqual(prompts[0]['expected'], '桌上。')

    def test_final_target_scope_skips_early_assistant_replies(self):
        class Tokenizer:
            eos_token = '<eos>'
            eos_token_id = 3
            pad_token_id = 0

            def apply_chat_template(self, messages, **kwargs):
                return 'template'

            def __call__(
                self,
                text,
                return_tensors=None,
                add_special_tokens=False,
            ):
                return {
                    'input_ids': torch.arange(
                        max(1, len(text)),
                    ).unsqueeze(0)
                }

        conversations = [{
            'id': 'multi',
            'category': 'broad_replay',
            'messages': [
                {'role': 'user', 'content': '你好'},
                {
                    'role': 'assistant',
                    'content': 'How can I assist you today?',
                },
                {'role': 'user', 'content': '叶子为什么是绿色的？'},
                {
                    'role': 'assistant',
                    'content': '因为叶绿素主要吸收红光和蓝紫光。',
                },
            ],
        }]
        all_samples, _ = build_samples(
            conversations,
            Tokenizer(),
            target_scope='all',
        )
        final_samples, _ = build_samples(
            conversations,
            Tokenizer(),
            target_scope='final',
        )
        self.assertEqual(len(all_samples), 2)
        self.assertEqual(len(final_samples), 1)
        self.assertEqual(
            final_samples[0]['answer_ids'].numel(),
            len('因为叶绿素主要吸收红光和蓝紫光。<eos>'),
        )

    def test_negative_task_vector_initialization_is_explicit(self):
        class Adapter:
            def __init__(self):
                self.down = torch.zeros(2, 3)
                self.up = torch.ones(4, 2)

        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'adapter.pt'
            torch.save({
                'format': 'spora-deepseek-free-adapter-v3',
                'base_sha256': 'base',
                'projection_states': {
                    'model.layers.18.self_attn.q_proj': {
                        'down': torch.ones(2, 3),
                        'up': torch.ones(4, 2),
                    },
                },
            }, path)
            adapter = Adapter()
            names = initialize_projection_adapters(
                {'model.layers.18.self_attn.q_proj': adapter},
                path,
                'base',
                1.5,
            )
        self.assertEqual(
            names,
            ['model.layers.18.self_attn.q_proj'],
        )
        self.assertTrue(torch.equal(adapter.down, torch.ones(2, 3)))
        self.assertTrue(torch.equal(adapter.up, torch.full((4, 2), -1.5)))


if __name__ == '__main__':
    unittest.main()
