import unittest
from pathlib import Path

from scripts.spora_version_chat import VersionChat
from spora.research_constraint_state import check_response
from spora.research_revision_state import RevisionState


class VersionChatConstraintGuardTests(unittest.TestCase):
    def test_generated_answer_is_guarded_from_persistent_state(self):
        chat = VersionChat.__new__(VersionChat)
        chat.revision_state = RevisionState()
        chat.revision_state.observe('请用两条编号回答。')
        chat.revision_state.observe('最后再写“请确认”。')
        answer = chat.guard_constraint_answer('先检查资料。再确认结果。')
        state = chat.revision_state.constraint_state()
        self.assertEqual(check_response(answer, state), [])

    def test_default_cmd_does_not_enable_experimental_slot_fallback(self):
        root = Path(__file__).resolve().parents[1]
        command = (root / 'spora_tensor_state_chat.cmd').read_text(encoding='utf-8')
        self.assertNotIn('--constraint-slot-router-dir', command)

    def test_one_shot_exception_is_consumed_once(self):
        chat = VersionChat.__new__(VersionChat)
        chat.revision_state = RevisionState()
        chat.revision_state.observe('会议请用两条编号回答。')
        chat.revision_state.observe('这次算例外，用四条编号。')
        self.assertTrue(chat.consume_constraint_exception())
        self.assertEqual(
            chat.revision_state.constraint_state().active['numbered_items'],
            2,
        )
        self.assertFalse(chat.consume_constraint_exception())


if __name__ == '__main__':
    unittest.main()
