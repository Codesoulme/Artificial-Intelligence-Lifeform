import unittest

from spora.value_outcome_command import parse_outcome_command


class ValueOutcomeCommandTests(unittest.TestCase):
    def test_explicit_outcome_fields(self):
        self.assertEqual(
            parse_outcome_command('/outcome success user 0.9 任务完成'),
            {
                'outcome': 'success',
                'source': 'user',
                'score': 0.9,
                'text': '任务完成',
            },
        )
        self.assertEqual(
            parse_outcome_command('/outcome failure -1 没有回答'),
            {
                'outcome': 'failure',
                'source': 'user',
                'score': -1.0,
                'text': '没有回答',
            },
        )

    def test_non_command_and_invalid_score(self):
        self.assertIsNone(parse_outcome_command('结果怎么样？'))
        with self.assertRaises(ValueError):
            parse_outcome_command('/outcome success user 2 越界')


if __name__ == '__main__':
    unittest.main()
