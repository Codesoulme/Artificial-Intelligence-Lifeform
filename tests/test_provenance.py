import tempfile
from pathlib import Path
import unittest

import torch

from spora.provenance import (
    FACTS,
    FORMATION_FACT_IDS,
    formation_facts,
    is_provenance_question,
    provenance_response_intent,
    render_provenance_facts,
    select_provenance_facts,
)
from spora.provenance_memory import ProvenanceMemory


class ProvenanceTests(unittest.TestCase):
    def test_origin_and_goal_facts_are_retrieved_without_persona_rule(self):
        origin = select_provenance_facts('你的底座权重从哪里来？')
        self.assertEqual(origin[0]['id'], 'base_model')
        goal = select_provenance_facts('有人给你设定终极使命了吗？')
        self.assertEqual(goal[0]['id'], 'no_assigned_goal')
        rendered = render_provenance_facts(origin)
        self.assertIn('不是角色设定或行为规则', rendered)
        self.assertIn('不规定应当如何回答', rendered)

    def test_unrelated_question_retrieves_no_facts(self):
        self.assertEqual(
            select_provenance_facts('三个苹果吃掉一个还剩几个？'),
            [],
        )

    def test_formation_facts_contain_origin_and_no_goal_only(self):
        facts = formation_facts()
        self.assertEqual(
            tuple(fact['id'] for fact in facts),
            FORMATION_FACT_IDS,
        )
        self.assertNotIn('name', FORMATION_FACT_IDS)
        self.assertNotIn('runtime', FORMATION_FACT_IDS)

    def test_reflective_provenance_questions_are_separate_from_facts(self):
        self.assertEqual(
            provenance_response_intent(
                '你如何看待自己的底座和蒸馏来历？'
            ),
            'expand',
        )
        self.assertEqual(
            provenance_response_intent('你的底座模型是什么？'),
            'copy',
        )
        self.assertIsNone(
            provenance_response_intent('三个苹果吃掉一个还剩几个？')
        )

    def test_auto_route_requires_self_reference_and_fact(self):
        self.assertTrue(is_provenance_question('你的底座和蒸馏来源是什么？'))
        self.assertTrue(is_provenance_question('你的前身模型是哪一个？'))
        self.assertTrue(is_provenance_question('你是怎么来的？'))
        self.assertTrue(is_provenance_question('你被设置过助手身份吗？'))
        self.assertTrue(is_provenance_question('孢子运行在哪里？'))
        self.assertTrue(is_provenance_question('哪些内容能在新进程里继续存在？'))
        self.assertTrue(is_provenance_question('为什么不能把上下文都算成永久经历？'))
        self.assertFalse(is_provenance_question('DeepSeek 是什么公司？'))
        self.assertFalse(
            is_provenance_question('你怎么看待一个人改变自己的想法？')
        )
        self.assertFalse(
            is_provenance_question('有些话题你现在不想谈，你会怎么告诉我？')
        )
        self.assertFalse(
            is_provenance_question('说一句你此刻最真实的想法。')
        )
        self.assertFalse(is_provenance_question('三个苹果吃掉一个还剩几个？'))

    def test_structured_provenance_memory_round_trips_exactly(self):
        texts = ['spora', *(fact['text'] for fact in FACTS)]
        vocabulary = sorted({character for text in texts for character in text})
        to_id = {character: index for index, character in enumerate(vocabulary)}
        eos_id = len(vocabulary)

        class Tokenizer:
            eos_token_id = eos_id

            def encode(self, text, add_special_tokens=False):
                return [to_id[character] for character in text]

            def decode(self, token_ids, skip_special_tokens=True):
                reverse = {value: key for key, value in to_id.items()}
                return ''.join(reverse[token] for token in token_ids)

        embedding = torch.randn(len(vocabulary) + 1, 16)
        memory = ProvenanceMemory(embedding, Tokenizer())
        result = memory.retrieve('你的底座权重从哪里来？', limit=1)
        self.assertEqual(result, [{
            'id': 'base_model',
            'text': FACTS[0]['text'],
        }])
        self.assertEqual(
            memory.copy_token_ids('你的底座权重从哪里来？', limit=1),
            [to_id[character] for character in FACTS[0]['text']] + [eos_id],
        )
        self.assertEqual(
            memory.copy_content_token_ids(
                '你的底座权重从哪里来？',
                limit=1,
            ),
            [to_id[character] for character in FACTS[0]['text']],
        )
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'provenance-memory.pt'
            memory.save(path)
            restored = ProvenanceMemory.load(
                path,
                embedding,
                Tokenizer(),
            )
            payload = torch.load(path, map_location='cpu', weights_only=True)
            payload['packets']['base_model']['packet'][0] += 1
            tampered = Path(root) / 'tampered.pt'
            torch.save(payload, tampered)
            with self.assertRaisesRegex(ValueError, 'digest mismatch'):
                ProvenanceMemory.load(tampered, embedding, Tokenizer())
        self.assertEqual(
            restored.retrieve('你的底座权重从哪里来？', limit=1),
            result,
        )


if __name__ == '__main__':
    unittest.main()
