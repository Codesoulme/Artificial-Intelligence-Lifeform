import unittest

from spora.research_grounded_state_router import should_activate_grounded_state


class GroundedStateRouterTests(unittest.TestCase):
    def test_explicit_state_queries_and_updates_activate(self):
        questions = (
            '小安把蓝伞放在门边，阿澄随后把伞拿到车里。现在蓝伞在哪里？',
            '如果车里没有，回哪里找？',
            '取消拍照，改成赵晴发资料、苏瑶签到。',
            '现在谁负责什么？',
        )
        for question in questions:
            with self.subTest(question=question):
                self.assertTrue(should_activate_grounded_state(question))

    def test_near_ood_general_questions_do_not_activate(self):
        questions = (
            '时间序列如何对齐时间戳？',
            '请解释彩虹为什么会出现。',
            '给我一个安静的周末安排。',
            '你叫什么名字？',
            '九加四等于多少？',
            '把这句话改得礼貌一些。',
        )
        for question in questions:
            with self.subTest(question=question):
                self.assertFalse(should_activate_grounded_state(question))


if __name__ == '__main__':
    unittest.main()
