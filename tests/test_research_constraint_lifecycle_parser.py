import unittest

from spora.research_constraint_lifecycle_parser import (
    constraint_condition,
    fact_updates,
    is_local_exception,
    lifecycle_action,
)


class LifecycleParserTests(unittest.TestCase):
    def test_commands_exception_and_conditions(self):
        self.assertEqual(lifecycle_action('先暂停当前主题的约束。'), 'suspend')
        self.assertEqual(lifecycle_action('恢复这个主题的约束。'), 'resume')
        self.assertTrue(is_local_exception('这次算例外，用四条编号。'))
        self.assertEqual(
            constraint_condition('如果是正式场合，回答不超过八十个字。'),
            {'fact': 'formal', 'op': 'eq', 'value': True},
        )
        self.assertEqual(
            constraint_condition('如果不下雨，就用两条要点。'),
            {'fact': 'rain', 'op': 'eq', 'value': False},
        )
        self.assertEqual(fact_updates('现在是正式场合，而且正在下雨。'), {
            'formal': True,
            'rain': True,
        })


if __name__ == '__main__':
    unittest.main()
