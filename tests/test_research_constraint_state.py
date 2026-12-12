import json
import unittest

from spora.research_constraint_state import ConstraintState, check_response


class ConstraintStateTests(unittest.TestCase):
    def test_add_amend_revoke_retains_tombstones(self):
        state = ConstraintState()
        state.add('numbered_items', 3)
        state.amend('numbered_items', 2)
        state.add('ends_with', '请确认。')
        state.revoke('numbered_items')
        self.assertEqual(state.active, {'ends_with': '请确认。'})
        self.assertEqual(state.revoked, {'numbered_items': [3, 2]})
        payload = json.loads(state.json())
        self.assertEqual(payload['active'], [{'family': 'ends_with', 'value': '请确认。'}])
        self.assertEqual(payload['revoked'], [
            {'family': 'numbered_items', 'value': 3},
            {'family': 'numbered_items', 'value': 2},
        ])

    def test_checkers_are_exact(self):
        state = ConstraintState()
        state.add('numbered_items', 2)
        state.add('max_chars', 30)
        state.add('contains_phrase', '先验证')
        state.add('forbidden_word', '当然')
        state.add('ends_with', '请确认')
        state.add('no_punctuation', True)
        good = '1、先验证备份\n2、再恢复数据\n请确认'
        self.assertEqual(check_response(good, state), [])
        self.assertEqual(
            set(check_response('1. 当然先恢复。\n2. 再验证。', state)),
            {'contains_phrase', 'ends_with', 'forbidden_word', 'no_punctuation'},
        )

    def test_invalid_transitions_fail(self):
        state = ConstraintState()
        with self.assertRaises(ValueError):
            state.revoke('numbered_items')
        state.add('numbered_items', 2)
        with self.assertRaises(ValueError):
            state.add('numbered_items', 3)
        with self.assertRaises(ValueError):
            state.amend('numbered_items', 2)


if __name__ == '__main__':
    unittest.main()
