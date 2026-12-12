import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from spora.research_learned_revision_state import LearnedRevisionState
from spora.research_revision_state import RevisionState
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
        self.assertIsNone(unknown.presentation)
        clarification = execute_verified_task('帮我把那个改短一点。')
        self.assertEqual(clarification.status, 'clarification')
        self.assertIsNone(clarification.presentation)
        self.assertIsNone(execute_verified_task('请介绍一下你自己。'))

    def test_plan_result_carries_a_valid_presentation(self):
        result = execute_verified_task('给我一个三步的搬家计划，用编号。')
        self.assertEqual(result.task, 'planning')
        self.assertEqual(
            result.presentation['format'],
            'spora-generative-ui-v1',
        )
        self.assertEqual(
            result.presentation['root']['children'][1]['props']['items'],
            ['明确搬家目标。', '准备搬家所需物品。', '完成并检查搬家结果。'],
        )

    def test_geometry_control_requests_missing_center_distance(self):
        result = execute_verified_task(
            '求半径为R和r的两个圆的相交部分的面积，仅考虑相交的情况。'
        )
        self.assertEqual(result.task, 'geometry')
        self.assertEqual(result.status, 'verified')
        self.assertIn('圆心距', result.answer)

    def test_tool_result_enters_hash_chained_ledger_and_restores(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'state.json'
            learned = LearnedRevisionState(
                RevisionState(),
                None,
                None,
                None,
                state_path=path,
                head_sha256='a' * 64,
            )
            question = '17+8等于多少？只给数字。'
            result = execute_verified_task(question)
            event = learned.record_verified_task(question, result)
            self.assertEqual(event['kind'], 'tool.verified_result')
            self.assertEqual(event['source'], 'verified_tool')
            self.assertEqual(
                event['payload']['answer'],
                '25',
            )
            restored = LearnedRevisionState(
                RevisionState(),
                None,
                None,
                None,
                state_path=path,
                head_sha256='a' * 64,
            )
            self.assertEqual(
                restored.state.ledger_events[-1]['kind'],
                'tool.verified_result',
            )
            self.assertEqual(
                restored.state.verify_event_ledger()['head_hash'],
                restored.state.ledger_head_hash,
            )


if __name__ == '__main__':
    unittest.main()
