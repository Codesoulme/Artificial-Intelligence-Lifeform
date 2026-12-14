import unittest

import torch

from spora.research_condition_reply import ConditionReplyBridge
from spora.research_evidence_qualification import AssessedConditionState, Assessment


class ConditionReplyTests(unittest.TestCase):
    def test_neighbor_and_old_evidence_cannot_select_the_reply_state(self):
        state = AssessedConditionState(2, 2)
        address = (0, 0)
        state.assess(0, 1, Assessment.VERIFIED, 2)
        state.assess(1, 0, Assessment.VERIFIED, 3)
        self.assertEqual(ConditionReplyBridge.read(state, address), Assessment.UNVERIFIED)
        state.assess(*address, Assessment.VERIFIED, 4)
        self.assertFalse(state.assess(*address, Assessment.DENIED, 1))
        self.assertEqual(ConditionReplyBridge.read(state, address), Assessment.VERIFIED)
        state.assess(*address, Assessment.UNVERIFIED, 5)
        self.assertEqual(ConditionReplyBridge.read(state, address), Assessment.UNVERIFIED)
        state.assess(*address, Assessment.RETRACTED, 6)
        self.assertEqual(ConditionReplyBridge.read(state, address), Assessment.RETRACTED)

    def test_position_scoped_training_and_generation_agree_and_release(self):
        state = AssessedConditionState(1, 1)
        address = (0, 0)
        state.assess(*address, Assessment.VERIFIED, 1)
        bridge = ConditionReplyBridge(4, 2, use_query=False, positions=2)
        projection = torch.nn.Linear(4, 4, bias=False)
        hidden = torch.ones(1, 1, 4)
        with torch.no_grad():
            projection.weight.copy_(torch.eye(4))
            bridge.output.weight.fill_(.2)
            bridge.assessments.weight[int(Assessment.VERIFIED) * 2].fill_(.3)
            bridge.assessments.weight[int(Assessment.VERIFIED) * 2 + 1].fill_(-.4)
            expected = bridge(hidden.repeat(1, 3, 1), torch.tensor(int(Assessment.VERIFIED)))
        with bridge.active(projection, state, address):
            first = projection(hidden)
            state.assess(*address, Assessment.RETRACTED, 2)
            actual = torch.cat((first, projection(hidden), projection(hidden)), dim=1)
        torch.testing.assert_close(actual, expected)
        self.assertFalse(torch.equal(actual[:, :1], actual[:, 1:2]))
        torch.testing.assert_close(actual[:, 2:], hidden, atol=0, rtol=0)
        torch.testing.assert_close(projection(hidden), hidden, atol=0, rtol=0)


if __name__ == '__main__':
    unittest.main()
