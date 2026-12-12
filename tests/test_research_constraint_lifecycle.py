import unittest

from spora.research_constraint_lifecycle import (
    ACTIVE,
    EXPIRED,
    REVOKED,
    SUPERSEDED,
    SUSPENDED,
    ConstraintLifecycleState,
)


class ConstraintLifecycleTests(unittest.TestCase):
    def test_amend_supersedes_and_scope_switch_isolates(self):
        state = ConstraintLifecycleState()
        first = state.add('会议', 'numbered_items', 3, turn=1)
        second = state.amend('会议', 'numbered_items', 2, turn=2)
        state.add('旅行', 'max_chars', 80, turn=3)
        self.assertEqual(state.records[first]['status'], SUPERSEDED)
        self.assertEqual(state.records[second]['status'], ACTIVE)
        self.assertEqual(state.records[second]['supersedes'], first)
        self.assertEqual(state.active_records('会议')[0]['value'], 2)
        self.assertEqual(state.active_records('旅行')[0]['value'], 80)
        self.assertEqual(state.compile_constraints('会议').active['numbered_items'], 2)

    def test_revoke_and_scope_expiry_remove_only_active_scope(self):
        state = ConstraintLifecycleState()
        revoked = state.add('会议', 'ends_with', '请确认', turn=1)
        self.assertTrue(state.revoke('会议', 'ends_with', turn=2))
        self.assertEqual(state.records[revoked]['status'], REVOKED)
        expired = state.add('会议', 'numbered_items', 2, turn=3)
        state.add('旅行', 'max_chars', 60, turn=4)
        self.assertEqual(state.expire_scope('会议', turn=5), 1)
        self.assertEqual(state.records[expired]['status'], EXPIRED)
        self.assertEqual(state.active_records('会议'), [])
        self.assertEqual(len(state.active_records('旅行')), 1)

    def test_snapshot_restore_is_exact(self):
        state = ConstraintLifecycleState()
        state.add('会议', 'forbidden_word', '显然', turn=1)
        state.switch_scope('会议')
        snapshot = state.snapshot()
        restored = ConstraintLifecycleState()
        restored.restore(snapshot)
        self.assertEqual(restored.snapshot(), snapshot)
        self.assertEqual(restored.compile_constraints().active['forbidden_word'], '显然')

    def test_suspend_resume_exception_and_condition(self):
        state = ConstraintLifecycleState()
        numbered = state.add('会议', 'numbered_items', 2, turn=1)
        state.add(
            '会议',
            'max_chars',
            80,
            turn=2,
            condition={'fact': 'formal', 'op': 'eq', 'value': True},
        )
        self.assertEqual(
            state.compile_constraints('会议', facts={'formal': False}).active,
            {'numbered_items': 2},
        )
        self.assertEqual(
            state.compile_constraints('会议', facts={'formal': True}).active,
            {'numbered_items': 2, 'max_chars': 80},
        )
        self.assertEqual(state.suspend_scope('会议', turn=3), 2)
        self.assertEqual(state.records[numbered]['status'], SUSPENDED)
        self.assertEqual(state.compile_constraints('会议', facts={'formal': True}).active, {})
        self.assertEqual(state.resume_scope('会议', turn=4), 2)
        state.add_exception('会议', 'numbered_items', 4, turn=5)
        self.assertEqual(
            state.compile_constraints('会议', facts={'formal': True}).active['numbered_items'],
            4,
        )
        self.assertEqual(state.consume_exceptions('会议', turn=6), 1)
        self.assertEqual(
            state.compile_constraints('会议', facts={'formal': True}).active['numbered_items'],
            2,
        )


if __name__ == '__main__':
    unittest.main()
