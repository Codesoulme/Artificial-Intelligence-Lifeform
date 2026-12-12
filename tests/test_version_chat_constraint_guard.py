import unittest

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


if __name__ == '__main__':
    unittest.main()
