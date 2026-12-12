import json
import unittest
from pathlib import Path

from spora.research_constraint_guard import guard_constraint_response
from spora.research_constraint_state import ConstraintState, check_response


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/spora-constraint-state-v1-20261212/development.json'


class ConstraintGuardTests(unittest.TestCase):
    def test_all_development_states_can_be_guarded(self):
        payload = json.loads(DATA.read_text(encoding='utf-8'))
        for preference in payload['preferences']:
            state = ConstraintState()
            for item in preference['state']['active']:
                state.add(item['family'], item['value'])
            repaired = guard_constraint_response(preference['rejected'], state)
            self.assertEqual(check_response(repaired, state), [])

    def test_numbering_and_revoked_rule_are_not_inferred_from_tombstone(self):
        state = ConstraintState()
        state.add('ends_with', '请确认')
        state.revoked['numbered_items'] = [2]
        repaired = guard_constraint_response('1、旧编号内容。2、旧编号内容。', state)
        self.assertTrue(repaired.endswith('请确认'))
        self.assertNotRegex(repaired, r'^\s*1[.、]')


if __name__ == '__main__':
    unittest.main()
