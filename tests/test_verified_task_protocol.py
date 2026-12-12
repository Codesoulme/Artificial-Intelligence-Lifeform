import json
import unittest

from spora.verified_task_protocol import (
    FORMAT,
    execute_verified_task,
    verified_task_context,
)


class VerifiedTaskProtocolTests(unittest.TestCase):
    def test_arithmetic_result_is_structured_and_renderable(self):
        result = execute_verified_task('17+8等于多少？只给数字。')
        self.assertEqual(result.task, 'arithmetic')
        self.assertEqual(result.status, 'verified')
        self.assertEqual(result.answer, '25')
        self.assertEqual(result.confidence, 1.)
        context = json.loads(verified_task_context('17+8等于多少？只给数字。', result))
        self.assertEqual(context['verified_result']['format'], FORMAT)
        self.assertEqual(context['verified_result']['answer'], '25')
        self.assertIn('Preserve exact values', context['render_instruction'])

    def test_unknown_and_clarification_have_nonverified_status(self):
        unknown = execute_verified_task('现在的实时价格是多少？')
        self.assertEqual(unknown.status, 'unknown')
        clarification = execute_verified_task('帮我把那个改短一点。')
        self.assertEqual(clarification.status, 'clarification')
        self.assertIsNone(execute_verified_task('请介绍一下你自己。'))


if __name__ == '__main__':
    unittest.main()
