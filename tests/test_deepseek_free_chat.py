import unittest
import tempfile
from pathlib import Path

import torch
from torch import nn

from scripts.deepseek_spora_runtime_chat import (
    FREE_SYSTEM_PROMPT,
    SporaChat,
    WEIGHT_SHA,
    load_free_output_adapter,
    load_raw_free_chat,
)
from spora.provenance import formation_facts


class DeepSeekFreeChatTests(unittest.TestCase):
    def test_structured_evidence_is_fact_context_not_a_role(self):
        chat = object.__new__(SporaChat)
        chat.value_store = None
        chat.free_history = []
        messages = chat._free_messages(
            '小梅喜欢喝什么？',
            include_system=True,
            provenance_mode='off',
            structural_evidence={
                'identity_text': '小梅',
                'answer': '喜欢喝咖啡',
                'relation_temporal': 'past',
                'revision': 1,
            },
        )
        self.assertEqual(messages[-1]['role'], 'user')
        self.assertIn('喜欢喝咖啡', messages[-1]['content'])
        self.assertIn('时间范围：过去，版本：1', messages[-1]['content'])
        self.assertIn('不是角色设定', messages[-1]['content'])
        self.assertNotIn('你是小梅', messages[-1]['content'])
        evidence = {
            'identity_text': '小梅',
            'answer': '喜欢喝咖啡',
            'relation_temporal': 'past',
            'revision': 1,
        }
        after = chat._free_messages(
            '小梅喜欢喝什么？',
            include_system=True,
            provenance_mode='off',
            structural_evidence=evidence,
            structural_evidence_position='after_question',
        )
        self.assertTrue(after[-1]['content'].startswith('小梅喜欢喝什么？'))
        self.assertIn('喜欢喝咖啡', after[-1]['content'])
        system = chat._free_messages(
            '小梅喜欢喝什么？',
            include_system=True,
            provenance_mode='off',
            structural_evidence=evidence,
            structural_evidence_position='system',
        )
        self.assertEqual(system[0]['role'], 'system')
        self.assertIn('喜欢喝咖啡', system[0]['content'])
        self.assertEqual(system[-1]['content'], '小梅喜欢喝什么？')

    def test_structural_evidence_can_exclude_stale_assistant_answers(self):
        chat = object.__new__(SporaChat)
        chat.value_store = None
        chat.free_history = [
            {'role': 'user', 'content': '小梅现在喜欢喝什么？'},
            {'role': 'assistant', 'content': '小梅现在喜欢喝茶。'},
        ]
        messages = chat._free_messages(
            '阿宁现在喜欢喝什么？',
            include_system=True,
            provenance_mode='off',
            structural_evidence={
                'identity_text': '阿宁',
                'answer': '喜欢喝水',
                'relation_temporal': 'current',
                'revision': 3,
            },
            structural_history_mode='user_only',
        )
        self.assertEqual(
            [message['role'] for message in messages],
            ['user', 'user'],
        )
        self.assertNotIn('小梅现在喜欢喝茶', messages[0]['content'])
        self.assertIn('阿宁：喜欢喝水', messages[-1]['content'])

    def test_free_chat_injects_no_imposed_role_by_default(self):
        self.assertEqual(FREE_SYSTEM_PROMPT, '')

        class Memory:
            def retrieve_ids(self, fact_ids):
                by_id = {fact['id']: fact for fact in formation_facts()}
                return [
                    {'id': fact_id, 'text': by_id[fact_id]['text']}
                    for fact_id in fact_ids
                ]

        chat = object.__new__(SporaChat)
        chat.base = nn.Module()
        chat.tokenizer = None
        chat.value_store = None
        chat.free_history = []
        chat.provenance_memory = Memory()
        chat.last_provenance_facts = []
        chat.last_provenance_evidence = []
        chat.last_provenance_copy_ids = []
        chat.last_provenance_seed_ids = []
        messages = chat._free_messages(
            '你现在最想做什么？',
            provenance_mode='formation',
        )
        self.assertEqual(messages[0]['role'], 'system')
        self.assertIn('DeepSeek-R1-Distill-Qwen-1.5B', messages[0]['content'])
        self.assertIn('没有被写入可验证的预设使命', messages[0]['content'])
        self.assertNotIn('你是', messages[0]['content'])
        self.assertNotIn('固定助手角色', messages[0]['content'])

    def test_auto_uses_formation_or_exact_provenance_copy(self):
        chat = object.__new__(SporaChat)
        self.assertEqual(
            chat._effective_provenance_mode('你开心吗？', 'auto'),
            'formation',
        )
        self.assertEqual(
            chat._effective_provenance_mode('你的底座是什么？', 'auto'),
            'memory_copy',
        )
        self.assertEqual(
            chat._effective_provenance_mode(
                '你如何看待自己的底座来历？',
                'auto',
            ),
            'memory_seed',
        )
        self.assertEqual(
            chat._effective_provenance_mode(
                '你如何看待自己的底座来历？',
                'auto_seed',
            ),
            'memory_seed',
        )
        self.assertEqual(
            chat._effective_provenance_mode(
                '你的底座是什么？',
                'auto_seed',
            ),
            'memory_copy',
        )

    def test_raw_free_chat_can_use_an_in_memory_base(self):
        class Base(nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = nn.Parameter(torch.zeros(1))

        chat = load_raw_free_chat(base_loader=Base)
        self.assertIsInstance(chat, SporaChat)
        self.assertEqual(chat.free_layer_adapters, {})
        self.assertIsNone(chat.free_output_adapter)
        self.assertEqual(chat.free_device, 'cuda')

    def test_default_free_entry_rejects_missing_generation_witness(self):
        chat = object.__new__(SporaChat)
        chat.require_generation_witness = True
        with self.assertRaisesRegex(ValueError, 'Generation witness is required'):
            chat.free_answer('你现在想做什么？')

    def test_compact_output_adapter_loads_as_low_rank_increment(self):
        class Base(nn.Module):
            def __init__(self):
                super().__init__()
                self.lm_head = nn.Linear(2, 3, bias=False)

        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'adapter.pt'
            torch.save({
                'format': 'spora-deepseek-free-output-adapter-v1',
                'rank': 1,
                'state': {
                    'down': torch.ones(1, 2),
                    'up': torch.ones(3, 1),
                },
                'base_sha256': WEIGHT_SHA,
                'teacher_rows_sha256': 'teacher',
                'prompt': 'prompt',
            }, path)
            adapter = load_free_output_adapter(Base(), path)
            self.assertEqual(adapter.rank, 1)
            self.assertTrue(torch.equal(adapter.down, torch.ones(1, 2)))

    def test_free_answer_uses_neutral_reflection_and_records_experience(self):
        class Tokenizer:
            pad_token_id = 0
            eos_token_id = 3

            def apply_chat_template(self, messages, **kwargs):
                self.messages = messages
                return '<think>\nrendered chat'

            def __call__(
                self,
                text,
                return_tensors=None,
                add_special_tokens=True,
            ):
                self.text = text
                self.add_special_tokens = add_special_tokens
                return {'input_ids': torch.tensor([[1, 2]])}

            def decode(self, token_ids, skip_special_tokens=True):
                return '这是 DeepSeek 自己的回答。'

        class Base(nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = nn.Parameter(torch.zeros(1))
                self.model = nn.Module()
                self.model.layers = nn.ModuleList([nn.Identity()])

            def generate(self, **kwargs):
                self.adapter_was_active = isinstance(
                    self.model.layers[0],
                    nn.Linear,
                )
                return torch.tensor([[1, 2, 3]])

        class Store:
            def __init__(self):
                self.experiences = []

            def reflection_context(self, question):
                return '这是过去的回忆，不是规则。'

            def reflection_packet(self, question, **kwargs):
                return {
                    'format': 'spora-value-reflection-packet-v1',
                    'query': question,
                    'include_recent': kwargs.get('include_recent', False),
                    'records': [{'experience_id': 'reflection-1'}],
                    'context': '这是过去的回忆，不是规则。',
                }

            def record_experience(
                self,
                question,
                answer,
                **metadata,
            ):
                self.experiences.append((question, answer))
                return 'experience-id'

            def record_feedback(self, experience_id, question):
                return None

        tokenizer = Tokenizer()
        store = Store()
        chat = object.__new__(SporaChat)
        chat.base = Base()
        chat.tokenizer = tokenizer
        chat.value_store = store
        chat.free_history = []
        chat.last_value_experience_id = None
        chat.last_value_reflection = ''
        chat.free_output_adapter = None
        chat.free_layer_adapters = {0: nn.Linear(1, 1)}
        chat.free_projection_adapters = {}
        chat.provenance_memory = None
        chat.last_provenance_facts = []
        chat.last_provenance_evidence = []
        chat.last_provenance_copy_ids = []
        chat.last_provenance_seed_ids = []
        chat.last_provenance_route = 'off'
        result = chat.free_answer('你怎么看这件事？', max_new_tokens=32)
        self.assertEqual(result['source'], 'deepseek_free')
        self.assertTrue(result['value_reflection_used'])
        self.assertEqual(
            result['value_reflection_experience_ids'],
            ['reflection-1'],
        )
        self.assertEqual(result['think_mode'], 'closed')
        self.assertFalse(result['do_sample'])
        self.assertFalse(tokenizer.add_special_tokens)
        self.assertEqual(result['num_beams'], 1)
        self.assertTrue(result['include_system'])
        self.assertEqual(result['provenance_mode'], 'off')
        self.assertEqual(result['provenance_route'], 'off')
        self.assertEqual(result['provenance_evidence'], [])
        self.assertEqual(result['provenance_copy_ids'], [])
        self.assertEqual(result['provenance_seed_ids'], [])
        self.assertIn('</think>', tokenizer.text)
        self.assertEqual(
            result['answer'],
            '这是 DeepSeek 自己的回答。',
        )
        self.assertEqual(len(chat.free_history), 2)
        self.assertTrue(chat.base.adapter_was_active)
        self.assertIsInstance(chat.base.model.layers[0], nn.Identity)
        self.assertEqual(
            store.experiences,
            [('你怎么看这件事？', '这是 DeepSeek 自己的回答。')],
        )
        result = chat.free_answer(
            '你怎么看这件事？',
            max_new_tokens=32,
            record_experience=False,
        )
        self.assertIsNone(result['value_experience_id'])
        self.assertFalse(result['record_experience'])
        self.assertEqual(len(store.experiences), 1)

    def test_structural_memory_requires_an_integrated_decoder(self):
        chat = object.__new__(SporaChat)
        chat.decoder = None
        chat.state = None
        chat.free_output_adapter = None
        chat.free_layer_adapters = {}
        chat.free_projection_adapters = {}
        with self.assertRaises(ValueError):
            chat.free_answer(
                '你现在想做什么？',
                structural_memory=True,
            )

    def test_structural_copy_is_disabled_when_no_evidence_matches(self):
        chat = object.__new__(SporaChat)
        chat.structured_memory_answer = lambda question: None
        chat.structured_memory_miss = lambda question: None
        chat.free_answer = lambda question, **kwargs: {
            'answer': 'free',
            **kwargs,
        }
        result = chat.free_answer_with_structured_memory(
            '没有命中的问题',
            structural_evidence_copy=True,
        )
        self.assertFalse(result['structural_evidence_copy'])
        self.assertIsNone(result['structural_evidence'])
        self.assertIsNone(result['structural_miss'])

    def test_structural_miss_is_retrieval_context_not_a_refusal_rule(self):
        chat = object.__new__(SporaChat)
        chat.value_store = None
        chat.free_history = [
            {'role': 'user', 'content': '小宁现在喜欢喝什么？'},
            {'role': 'assistant', 'content': '阿宁喜欢喝水。'},
        ]
        messages = chat._free_messages(
            '小宁之前喜欢喝什么？',
            include_system=True,
            provenance_mode='off',
            structural_history_mode='none',
            structural_evidence_position='after_question',
            structural_miss={
                'reason': 'no_historical_revision',
                'identity_text': '阿宁',
            },
        )
        self.assertEqual(len(messages), 1)
        self.assertTrue(messages[0]['content'].startswith('小宁之前'))
        self.assertIn('没有可验证的历史 revision', messages[0]['content'])
        self.assertIn('不是角色设定或回答规则', messages[0]['content'])


if __name__ == '__main__':
    unittest.main()
