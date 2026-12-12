import unittest

from spora.qwen_memory_router import (
    is_explicit_memory_query,
    is_personal_memory_query,
    needs_persistent_memory,
)


class QwenMemoryRouterTests(unittest.TestCase):
    def test_explicit_prior_experience_requests_memory(self):
        for question in (
            '你还记得我对什么过敏吗？',
            '根据我以前的跑步情况，建议这周训练量。',
            '结合我之前说过的沟通偏好，帮我写封邮件。',
            '沿用我们以前定下的预算目标。',
        ):
            with self.subTest(question=question):
                self.assertTrue(needs_persistent_memory(question))

    def test_direct_first_person_questions_route_to_structured_memory(self):
        for question in (
            '我对什么过敏？',
            '我住在哪里？',
            '我的生日是什么时候？',
            '我喜欢喝什么？',
        ):
            with self.subTest(question=question):
                self.assertTrue(is_personal_memory_query(question))
                self.assertTrue(needs_persistent_memory(question))
                self.assertFalse(is_explicit_memory_query(question))

    def test_explicit_prior_experience_is_distinct_from_direct_query(self):
        self.assertTrue(is_explicit_memory_query('你还记得我对什么过敏吗？'))
        self.assertFalse(is_explicit_memory_query('我对什么过敏？'))

    def test_general_knowledge_and_current_context_do_not_force_memory(self):
        for question in (
            '为什么天空看起来是蓝色的？',
            '把我刚才说的话改短一点。',
            '请忽略我的个人背景，给出通用建议。',
            '不要查阅记忆，只回答当前问题。',
        ):
            with self.subTest(question=question):
                self.assertFalse(needs_persistent_memory(question))


if __name__ == '__main__':
    unittest.main()
