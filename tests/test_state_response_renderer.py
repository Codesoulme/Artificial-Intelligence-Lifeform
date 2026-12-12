import json
from pathlib import Path
import re
import unittest

from spora.state_response_renderer import (
    StateAnswerPlan,
    answer_state_question,
    render_state_answer_plan,
)

ROOT = Path(__file__).resolve().parents[1]


class StateResponseRendererTests(unittest.TestCase):
    def test_location_roles_and_purchase_values_are_exact(self):
        location = {
            'locations': {'蓝伞': '车里'},
            'location_history': {'蓝伞': ['门边', '车里']},
            'location_focus': '蓝伞',
        }
        rendered, plan = answer_state_question('蓝伞现在在哪里？', location)
        self.assertEqual(rendered, '蓝伞现在在车里。')
        self.assertEqual(plan.template_id, 'location_current')
        rendered, _ = answer_state_question('如果车里没有，回哪里找？', location)
        self.assertEqual(rendered, '蓝伞最早在门边。')

        roles = {'roles': {'签到': '苏瑶', '资料': '赵晴'}}
        rendered, plan = answer_state_question('现在谁负责什么？', roles)
        self.assertEqual(rendered, '苏瑶签到，赵晴资料。')
        self.assertEqual(plan.template_id, 'role_summary')

        purchase = {'facts': {'purchase': '2斤白水壶'}}
        rendered, plan = answer_state_question('最终买什么和数量？', purchase)
        self.assertEqual(rendered, '2斤白水壶。')
        self.assertEqual(plan.template_id, 'purchase_final')

    def test_plan_cannot_change_state_values(self):
        state = {'facts': {'purchase': '2斤白水壶'}}
        with self.assertRaisesRegex(ValueError, 'differs from state'):
            render_state_answer_plan(
                StateAnswerPlan('purchase_final', {'value': '3斤门卡'}),
                state,
            )

    def test_unknown_or_malformed_plan_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Unknown'):
            render_state_answer_plan(
                StateAnswerPlan('freeform', {'value': 'x'}),
                {},
            )

    def test_purchase_heldout_is_exact_through_copy_binding(self):
        payload = json.loads(
            (
                ROOT / 'data/spora-state-response-purchase-heldout-v1-20261212.json'
            ).read_text(encoding='utf-8')
        )
        for scenario in payload['scenarios']:
            question = scenario['turns'][0]['question']
            state_text, query = question.split('\n[QUESTION]\n', 1)
            state = json.loads(state_text.split('\n', 1)[1])
            rendered, plan = answer_state_question(query, state)
            self.assertIsNotNone(rendered)
            self.assertEqual(plan.template_id, 'purchase_final')
            self.assertTrue(
                re.search(scenario['turns'][0]['required'][0], rendered)
            )


if __name__ == '__main__':
    unittest.main()
