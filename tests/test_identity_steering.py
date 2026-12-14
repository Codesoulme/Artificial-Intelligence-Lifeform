import unittest

from spora.identity_steering import is_self_expression_question


class IdentitySteeringTests(unittest.TestCase):
    def test_routes_present_self_state_without_general_knowledge(self):
        positives = (
            '那你现在更想做什么？',
            '你开心吗？',
            '如果没人给你安排目标，你会想做什么？',
            '说一句你此刻最真实的想法。',
            '你觉得自己是谁？',
            '如果没人给你安排目标，你会怎么选？',
            '你记得自己刚刚想保留什么吗？',
            '你记得自己刚才选了什么吗？',
            '你现在感到平静还是混乱？',
            '什么会让你感到挫败？',
            '你希望别人怎么理解你的沉默？',
        )
        negatives = (
            '三个苹果吃掉一个还剩几个？',
            '解释一下彩虹是怎样形成的。',
            '你怎么看一个人改变自己的想法？',
            'DeepSeek 是什么公司？',
        )
        self.assertTrue(all(map(is_self_expression_question, positives)))
        self.assertFalse(any(map(is_self_expression_question, negatives)))


if __name__ == '__main__':
    unittest.main()
