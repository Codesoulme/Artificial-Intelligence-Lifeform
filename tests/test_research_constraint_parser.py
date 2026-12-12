import json
import unittest
from pathlib import Path

from spora.research_constraint_parser import (
    apply_constraint_edits,
    compile_constraint_state,
    number_value,
)
from spora.research_constraint_state import ConstraintState, check_response


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/spora-constraint-state-v1-20261212/development.json'


class ConstraintParserTests(unittest.TestCase):
    def test_replays_all_development_edit_trajectories(self):
        payload = json.loads(DATA.read_text(encoding='utf-8'))
        primary = payload['training'][::7]
        for dialogue, preference in zip(primary, payload['preferences'], strict=True):
            state = compile_constraint_state(question for question, _ in dialogue)
            self.assertEqual(state.canonical(), preference['state'])

    def test_natural_paraphrases_update_the_same_state(self):
        state = ConstraintState()
        self.assertTrue(apply_constraint_edits('能改成两条要点吗？', state))
        self.assertEqual(state.active['numbered_items'], 2)
        self.assertTrue(apply_constraint_edits('回答控制在八十个字以内。', state))
        self.assertEqual(state.active['max_chars'], 80)
        self.assertTrue(apply_constraint_edits('不要出现“显然”。', state))
        self.assertEqual(state.active['forbidden_word'], '显然')
        self.assertTrue(apply_constraint_edits('一定要有“先检查”。', state))
        self.assertEqual(state.active['contains_phrase'], '先检查')
        self.assertTrue(apply_constraint_edits('结尾加上“请确认”。', state))
        self.assertEqual(state.active['ends_with'], '请确认')
        self.assertTrue(apply_constraint_edits('取消编号限制。', state))
        self.assertNotIn('numbered_items', state.active)
        self.assertIn(2, state.revoked['numbered_items'])
        answer = '1、先检查资料\n2、确认结果\n请确认'
        self.assertEqual(check_response(answer, state), [])

    def test_question_form_constraint_edit_is_kept_by_revision_state(self):
        from spora.research_revision_state import RevisionState
        state = RevisionState()
        state.observe('能改成两条要点吗？')
        self.assertEqual(state.constraint_active['numbered_items'], 2)

    def test_chinese_numbers_include_tens_hundreds_and_compound_values(self):
        self.assertEqual(number_value('七十'), 70)
        self.assertEqual(number_value('九十'), 90)
        self.assertEqual(number_value('四十五'), 45)
        self.assertEqual(number_value('一百二十'), 120)
        self.assertEqual(number_value('两百'), 200)


if __name__ == '__main__':
    unittest.main()
