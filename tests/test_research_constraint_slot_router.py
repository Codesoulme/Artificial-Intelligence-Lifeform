import unittest

from spora.research_constraint_slot_router import (
    ACTION_LABELS,
    FAMILY_LABELS,
    apply_slot_edit,
    extract_slot_value,
    reconcile_action,
    reconcile_family,
    split_operation_label,
)
from spora.research_constraint_state import ConstraintState


class ConstraintSlotRouterTests(unittest.TestCase):
    def test_label_factorization(self):
        self.assertEqual(split_operation_label('general'), ('general', 'general'))
        self.assertEqual(split_operation_label('numbered_amend'), ('amend', 'numbered'))
        self.assertEqual(split_operation_label('max_chars_revoke'), ('revoke', 'max_chars'))
        self.assertEqual(ACTION_LABELS[0], 'general')
        self.assertEqual(FAMILY_LABELS[0], 'general')

    def test_direction_priors_reconcile_ambiguous_slots(self):
        self.assertEqual(reconcile_action('恢复标点。', 'add'), 'revoke')
        self.assertEqual(reconcile_action('字数限制调整成50字。', 'general'), 'amend')
        self.assertEqual(reconcile_action('按五项编号整理。', 'general'), 'add')
        self.assertEqual(reconcile_family('长度要求取消。', 'general'), 'max_chars')
        self.assertEqual(reconcile_family('记得出现“备份”。', 'forbidden'), 'contains')

    def test_slot_application_requires_extractable_value(self):
        state = ConstraintState()
        self.assertTrue(apply_slot_edit('按五项编号整理。', state, 'add', 'numbered'))
        self.assertEqual(state.active['numbered_items'], 5)
        self.assertTrue(apply_slot_edit('改成两条。', state, 'amend', 'numbered'))
        self.assertFalse(apply_slot_edit('改成两条。', state, 'amend', 'numbered'))
        self.assertIsNone(extract_slot_value('不需要数值。', 'max_chars'))


if __name__ == '__main__':
    unittest.main()
