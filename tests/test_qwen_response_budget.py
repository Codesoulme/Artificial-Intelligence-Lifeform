import unittest
from unittest.mock import patch

from scripts.spora_qwen_chat import QwenSPORAChat, render_chat_text
from spora.qwen_response_budget import (
    AUTO_CONTINUATION_TOTAL,
    RETRY_FAILED_NOTICE,
    STAGED_NOTICE,
    continuation_budget,
    continuation_guidance,
    continuation_is_repetitive,
    deduplicate_headings,
    direct_retry_prompt,
    duplicate_heading_pairs,
    generation_budget,
    generation_plan,
    heading_titles,
    is_meta_only_answer,
    length_target_reached,
    merge_continuation,
    requested_characters,
    segment_repetition_score,
    trim_incomplete,
)


class QwenResponseBudgetTests(unittest.TestCase):
    def test_history_is_bounded_by_tokens(self):
        class Tokenizer:
            def encode(self, text, add_special_tokens=False):
                return list(text)

            def decode(self, token_ids, skip_special_tokens=True):
                return ''.join(token_ids)

        chat = QwenSPORAChat.__new__(QwenSPORAChat)
        chat.tokenizer = Tokenizer()
        history = [
            {'role': 'user', 'content': 'abc'},
            {'role': 'assistant', 'content': 'defgh'},
        ]
        with patch('scripts.spora_qwen_chat.MAX_HISTORY_TOKENS', 4):
            bounded = chat._bounded_history(history)
        self.assertEqual(
            bounded,
            [{'role': 'assistant', 'content': 'defg'}],
        )

    def test_chat_template_output_is_normalized_to_text(self):
        class Tokenizer:
            def __init__(self, value):
                self.value = value

            def apply_chat_template(self, *args, **kwargs):
                return self.value

            def decode(self, token_ids, skip_special_tokens=False):
                return 'decoded:' + ','.join(map(str, token_ids))

        self.assertEqual(
            render_chat_text(Tokenizer([1, 2]), []),
            'decoded:1,2',
        )
        self.assertEqual(
            render_chat_text(Tokenizer(['a', 'b']), []),
            'ab',
        )

    def test_question_type_selects_budget(self):
        self.assertEqual(generation_budget('你好。', 256), 256)
        self.assertEqual(generation_budget('请解释一下这个现象。', 256), 320)
        self.assertEqual(generation_budget('请写一篇2000字左右的完整论文。', 256), 512)

    def test_explicit_length_changes_the_total_but_not_the_hard_cap(self):
        self.assertEqual(requested_characters('回答需1000字：'), 1000)
        self.assertIsNone(requested_characters('只回答三个字。'))
        thousand = generation_plan('回答需1000字：说明原因。', 256)
        self.assertEqual(thousand.initial_tokens, 512)
        self.assertEqual(thousand.total_tokens, 1256)
        self.assertEqual(thousand.requested_characters, 1000)
        self.assertEqual(thousand.target_characters, 1000)
        self.assertEqual(thousand.expected_segments, 3)
        long = generation_plan('写一篇6000字的文章。', 256)
        self.assertEqual(long.total_tokens, 2048)
        self.assertEqual(long.expected_segments, 4)

    def test_followup_after_a_long_answer_keeps_a_longer_budget(self):
        history = [
            {'role': 'assistant', 'content': '长' * 800},
        ]
        plan = generation_plan('将上面的内容再整合一下。', 256, history)
        self.assertEqual(plan.initial_tokens, 256)
        self.assertEqual(plan.total_tokens, 1024)
        ordinary = generation_plan('今天天气怎么样？', 256, history)
        self.assertEqual(ordinary.total_tokens, 768)

    def test_length_target_uses_visible_characters_and_tolerance(self):
        self.assertTrue(length_target_reached('字' * 800, 1000))
        self.assertFalse(length_target_reached('字' * 799, 1000))
        self.assertFalse(length_target_reached('字 字', 4))
        self.assertTrue(length_target_reached('任何回答', None))

    def test_meta_only_reply_and_direct_retry_prompt(self):
        self.assertTrue(
            is_meta_only_answer('明白了，请继续提出您的需求。')
        )
        self.assertFalse(is_meta_only_answer('这是完整的扩写正文。' * 20))
        prompt = direct_retry_prompt('增加各段字数')
        self.assertIn('增加各段字数', prompt)
        self.assertIn('不要询问用户', prompt)

    def test_heading_guidance_rejects_similar_sections(self):
        answer = (
            '### 二是会计职业资格与认证\n'
            '正文。\n'
            '### 三是会计职业资格的联合认证\n'
            '更多正文。'
        )
        self.assertEqual(
            heading_titles(answer),
            ['二是会计职业资格与认证', '三是会计职业资格的联合认证'],
        )
        self.assertTrue(duplicate_heading_pairs(answer))
        guidance = continuation_guidance(answer, 600)
        self.assertIn('会计职业资格', guidance)
        self.assertIn('不得重复', guidance)
        self.assertIn('目标是至少 600 字', guidance)

    def test_segment_repetition_guard_rejects_duplicate_text(self):
        existing = '会计职业道德要求持续教育并接受监督。' * 5
        duplicate = '会计职业道德要求持续教育并接受监督。' * 5
        novel = ''.join(
            chr(0x4E00 + index)
            for index in range(300)
        )
        self.assertGreaterEqual(
            segment_repetition_score(existing, duplicate),
            .68,
        )
        self.assertTrue(continuation_is_repetitive(existing, duplicate))
        self.assertFalse(continuation_is_repetitive(existing, novel))
        self.assertTrue(
            continuation_is_repetitive(
                '完全不同的已有正文。',
                '重复句子内部循环。' * 20,
            )
        )

    def test_duplicate_headings_are_removed_without_dropping_body(self):
        answer = (
            '### 会计职业资格与认证\n'
            '第一段正文。\n'
            '### 会计职业资格的联合认证\n'
            '第二段正文。'
        )
        cleaned = deduplicate_headings(answer)
        self.assertEqual(cleaned.count('###'), 1)
        self.assertIn('第一段正文。', cleaned)
        self.assertIn('第二段正文。', cleaned)
        long_title = '### ' + '长' * 61 + '\n正文'
        self.assertEqual(heading_titles(long_title), [])

    def test_chat_deduplicates_generated_headings(self):
        chat = QwenSPORAChat.__new__(QwenSPORAChat)
        chat.max_new_tokens = 256
        chat.history = []

        def fake_generate(question, memory_read, **kwargs):
            return {
                'answer': (
                    '### 会计职业资格与认证\n第一段。\n'
                    '### 会计职业资格的联合认证\n第二段。'
                ),
                'eos': True,
                'limit': 256,
            }

        chat._generate = fake_generate
        result = chat._generate_complete('你好。', False)
        self.assertEqual(result['answer'].count('###'), 1)
        self.assertIn('第一段。', result['answer'])
        self.assertIn('第二段。', result['answer'])

    def test_chat_drops_repetitive_continuation_and_stages(self):
        chat = QwenSPORAChat.__new__(QwenSPORAChat)
        chat.max_new_tokens = 256
        chat.history = []
        base = ''.join(
            chr(0x4E00 + index)
            for index in range(120)
        )
        replies = [
            {'answer': base, 'eos': False, 'limit': 256},
            {'answer': base, 'eos': True, 'limit': 256},
        ]

        def fake_generate(question, memory_read, **kwargs):
            return replies.pop(0)

        chat._generate = fake_generate
        result = chat._generate_complete('你好。', False)
        self.assertEqual(result['repetition_guard_count'], 1)
        self.assertFalse(result['eos'])
        self.assertEqual(result['answer'], base)

    def test_chat_retries_a_degenerate_initial_segment(self):
        chat = QwenSPORAChat.__new__(QwenSPORAChat)
        chat.max_new_tokens = 256
        chat.history = []
        bad = '重复句子内部循环。' * 20
        good = ''.join(
            chr(0x4E00 + index)
            for index in range(200)
        )
        replies = [
            {'answer': bad, 'eos': True, 'limit': 256},
            {'answer': good, 'eos': True, 'limit': 256},
        ]

        def fake_generate(question, memory_read, **kwargs):
            return replies.pop(0)

        chat._generate = fake_generate
        result = chat._generate_complete('你好。', False)
        self.assertEqual(result['retry_count'], 1)
        self.assertEqual(result['repetition_guard_count'], 1)
        self.assertFalse(result['quality_failure'])
        self.assertEqual(result['answer'], good)

    def test_free_mode_preserves_model_answer_without_repair(self):
        chat = QwenSPORAChat.__new__(QwenSPORAChat)
        chat.max_new_tokens = 256
        chat.history = []
        chat.answer_mode = 'free'
        raw = '明白了，请继续提出您的需求。'

        def fake_generate(question, memory_read, **kwargs):
            return {'answer': raw, 'eos': True, 'limit': 256}

        chat._generate = fake_generate
        result = chat._generate_complete('你好。', False)
        self.assertEqual(result['answer'], raw)
        self.assertEqual(result['retry_count'], 0)
        self.assertEqual(result['repetition_guard_count'], 0)
        self.assertFalse(result['quality_failure'])

    def test_free_mode_can_disable_auto_continuation_for_fair_comparison(self):
        chat = QwenSPORAChat.__new__(QwenSPORAChat)
        chat.max_new_tokens = 64
        chat.history = []
        chat.answer_mode = 'free'
        chat.allow_auto_continuation = False
        calls = []

        def fake_generate(question, memory_read, **kwargs):
            calls.append(question)
            return {'answer': '只生成这一段。', 'eos': False, 'limit': 64}

        chat._generate = fake_generate
        result = chat._generate_complete('你好。', False)
        self.assertEqual(calls, ['你好。'])
        self.assertEqual(result['segments'], 1)
        self.assertFalse(result['eos'])

    def test_free_mode_injects_no_identity_prompt(self):
        chat = QwenSPORAChat.__new__(QwenSPORAChat)
        chat.answer_mode = 'free'
        free_prompt = chat._system_prompt()
        chat.answer_mode = 'guided'
        guided_prompt = chat._system_prompt()
        self.assertEqual(free_prompt, '')
        self.assertNotIn('你是', free_prompt)
        self.assertNotIn('不编造', free_prompt)
        self.assertIn('不编造', guided_prompt)

    def test_free_mode_injects_value_memories_as_neutral_reflection(self):
        class Store:
            def reflection_context(self, question):
                return '以下是我自己的相关经验，只是回忆。'

        chat = QwenSPORAChat.__new__(QwenSPORAChat)
        chat.answer_mode = 'free'
        chat.value_store = Store()
        messages = chat._system_messages('继续评论耳机')
        self.assertEqual(len(messages), 1)
        self.assertIn('只是回忆', messages[0]['content'])
        self.assertIn('只是回忆', chat.last_value_reflection)

    def test_free_chat_turn_skips_deterministic_control_answer(self):
        chat = QwenSPORAChat.__new__(QwenSPORAChat)
        chat.answer_mode = 'free'
        chat.memory_mode = 'off'
        chat.history = []
        chat.staged = None
        chat.last_generation_eos = True

        class Revision:
            def observe(self, question):
                return None

            def reset(self):
                return None

            def answer(self, question):
                raise AssertionError('free mode must not use revision answers')

        chat.revision = Revision()
        chat._generate_complete = lambda question, memory_read: {
            'answer': '这是模型自己的回答。',
            'eos': True,
            'limit': 192,
            'segments': 1,
            'total_limit': 768,
            'expected_segments': 4,
            'requested_characters': None,
            'target_characters': None,
            'target_reached': True,
            'visible_characters': 10,
            'retry_count': 0,
            'repetition_guard_count': 0,
            'quality_failure': False,
        }
        result = chat.turn('用中文回答我')
        self.assertEqual(result['source'], 'qwen')
        self.assertEqual(result['answer'], '这是模型自己的回答。')

    def test_continuation_budget_is_bounded_by_the_turn_total(self):
        self.assertEqual(continuation_budget(256, 256), 256)
        self.assertEqual(
            continuation_budget(512, 512),
            AUTO_CONTINUATION_TOTAL - 512,
        )
        self.assertEqual(continuation_budget(256, 768), 0)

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
        chat.max_new_tokens = 256
        chat.staged = {
            'question': '你好。',
            'answer': '第一段。',
        }
        chat.history = [
            {'role': 'user', 'content': '你好。'},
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
        self.assertEqual(calls[0][2]['original_question'], '你好。')

    def test_chat_automatically_continues_an_incomplete_answer(self):
        chat = QwenSPORAChat.__new__(QwenSPORAChat)
        chat.max_new_tokens = 256
        chat.history = []
        calls = []
        replies = [
            {
                'answer': '第一段已经完成。第二段没有结束',
                'eos': False,
                'limit': 256,
            },
            {
                'answer': '第二段没有结束。',
                'eos': True,
                'limit': 256,
            },
        ]

        def fake_generate(question, memory_read, **kwargs):
            calls.append((question, memory_read, kwargs))
            return replies.pop(0)

        chat._generate = fake_generate
        result = chat._generate_complete('你好。', False)
        self.assertTrue(result['eos'])
        self.assertEqual(result['segments'], 2)
        self.assertEqual(result['limit'], 512)
        self.assertEqual(
            result['answer'],
            '第一段已经完成。\n\n第二段没有结束。',
        )
        self.assertTrue(calls[1][2]['continuation'])
        self.assertEqual(calls[1][2]['limit_override'], 256)

    def test_eos_before_requested_length_triggers_continuation(self):
        chat = QwenSPORAChat.__new__(QwenSPORAChat)
        chat.max_new_tokens = 256
        chat.history = []
        calls = []
        replies = [
            {'answer': '短。', 'eos': True, 'limit': 512},
            {
                'answer': ''.join(
                    chr(0x4E00 + index)
                    for index in range(1100)
                ),
                'eos': True,
                'limit': 512,
            },
        ]

        def fake_generate(question, memory_read, **kwargs):
            calls.append((question, memory_read, kwargs))
            return replies.pop(0)

        chat._generate = fake_generate
        result = chat._generate_complete('回答需1000字。', False)
        self.assertEqual(result['segments'], 2)
        self.assertTrue(result['target_reached'])
        self.assertIn('目标', calls[1][2]['continuation_instruction'])

    def test_meta_reply_is_discarded_and_retried_directly(self):
        chat = QwenSPORAChat.__new__(QwenSPORAChat)
        chat.max_new_tokens = 192
        chat.history = [
            {'role': 'user', 'content': '先写正文。'},
            {'role': 'assistant', 'content': '长' * 900},
        ]
        calls = []
        replies = [
            {
                'answer': '明白了，请继续提供您的需求。',
                'eos': True,
                'limit': 192,
            },
            {
                'answer': ''.join(
                    chr(0x4E00 + index)
                    for index in range(1000)
                ),
                'eos': True,
                'limit': 192,
            },
        ]

        def fake_generate(question, memory_read, **kwargs):
            calls.append((question, memory_read, kwargs))
            return replies.pop(0)

        chat._generate = fake_generate
        result = chat._generate_complete('增加各段字数', False)
        self.assertEqual(result['retry_count'], 1)
        self.assertTrue(result['target_reached'])
        self.assertNotIn('明白', result['answer'])
        self.assertIn('不要询问用户', calls[1][0])

    def test_failed_direct_retry_returns_an_honest_notice(self):
        chat = QwenSPORAChat.__new__(QwenSPORAChat)
        chat.max_new_tokens = 192
        chat.history = [
            {'role': 'assistant', 'content': '长' * 900},
        ]
        replies = [
            {
                'answer': '明白了，请继续提出您的需求。',
                'eos': True,
                'limit': 192,
            },
            {
                'answer': '好的，请继续提供更多内容。',
                'eos': True,
                'limit': 192,
            },
        ]

        def fake_generate(question, memory_read, **kwargs):
            return replies.pop(0)

        chat._generate = fake_generate
        result = chat._generate_complete('增加各段字数', False)
        self.assertFalse(result['target_reached'])
        self.assertEqual(result['answer'], RETRY_FAILED_NOTICE)
        self.assertEqual(result['retry_count'], 1)

    def test_auto_continuation_honors_explicit_total_budget(self):
        chat = QwenSPORAChat.__new__(QwenSPORAChat)
        chat.max_new_tokens = 256
        chat.history = []
        calls = []
        replies = [
            {'answer': '第一段。', 'eos': False, 'limit': 512},
            {'answer': '第二段。', 'eos': False, 'limit': 512},
            {'answer': '第三段。', 'eos': False, 'limit': 232},
        ]

        def fake_generate(question, memory_read, **kwargs):
            calls.append((question, memory_read, kwargs))
            return replies.pop(0)

        chat._generate = fake_generate
        result = chat._generate_complete('回答需1000字：说明原因。', False)
        self.assertFalse(result['eos'])
        self.assertEqual(result['segments'], 3)
        self.assertEqual(result['limit'], 1256)
        self.assertEqual(result['total_limit'], 1256)
        self.assertEqual(
            [call[2]['limit_override'] for call in calls],
            [512, 512, 232],
        )


if __name__ == '__main__':
    unittest.main()
