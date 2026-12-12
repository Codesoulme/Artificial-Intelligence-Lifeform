import unittest

from scripts.audit_spora_constraint_state_chat import (
    extract_state,
    state_from_payload,
)


class ConstraintStateChatAuditTests(unittest.TestCase):
    def test_extracts_json_and_active_constraints(self):
        answer = '结果如下：{"active": [{"family": "numbered_items", "value": 2}], "revoked": []}'
        payload = extract_state(answer)
        state = state_from_payload(payload)
        self.assertEqual(state.active, {'numbered_items': 2})
        self.assertEqual(state.revoked, {})

    def test_rejects_wrong_schema(self):
        with self.assertRaises(ValueError):
            state_from_payload({'active': []})


if __name__ == '__main__':
    unittest.main()
