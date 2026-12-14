import io
import unittest

import torch

from spora.research_condition_evidence import ConditionStatus
from spora.research_evidence_qualification import Assessment, AssessedConditionState


class AssessedConditionStateTests(unittest.TestCase):
    def test_failed_verification_keeps_old_fact_and_holds_fresh_action(self):
        state = AssessedConditionState(2, 2)
        state.assess(0, 0, Assessment.VERIFIED, 3)
        state.assess(1, 0, Assessment.VERIFIED, 3)
        state.assess(0, 0, Assessment.UNVERIFIED, 7)
        self.assertEqual(state.resolve(0, 0), ConditionStatus.VERIFIED)
        self.assertEqual(state.current(0, 0), ConditionStatus.UNKNOWN)
        self.assertEqual(state.current(1, 0), ConditionStatus.VERIFIED)
        self.assertFalse(state.assess(0, 0, Assessment.VERIFIED, 6))
        self.assertEqual(int(state.observed_at[0, 0]), 3)
        self.assertTrue(state.assess(0, 0, Assessment.VERIFIED, 8))
        self.assertEqual(state.current(0, 0), ConditionStatus.VERIFIED)

    def test_retraction_and_denial_are_separate_and_reloadable(self):
        state = AssessedConditionState(1, 2)
        state.observe(0, 0, ConditionStatus.VERIFIED, 2)
        state.observe(0, 1, ConditionStatus.VERIFIED, 2)
        state.assess(0, 0, Assessment.RETRACTED, 4)
        state.assess(0, 1, Assessment.DENIED, 4)
        payload = io.BytesIO()
        torch.save(state.state_dict(), payload)
        payload.seek(0)
        restored = AssessedConditionState(1, 2)
        restored.load_state_dict(torch.load(payload, weights_only=True))
        self.assertEqual(restored.current(0, 0), ConditionStatus.UNKNOWN)
        self.assertEqual(restored.current(0, 1), ConditionStatus.DENIED)
        self.assertEqual(int(restored.observed_at[0, 0]), 4)

    def test_replaying_the_same_attempt_cannot_change_its_verdict(self):
        state = AssessedConditionState(1, 1)
        self.assertTrue(state.assess(0, 0, Assessment.UNVERIFIED, 4))
        self.assertFalse(state.assess(0, 0, Assessment.UNVERIFIED, 4))
        with self.assertRaises(ValueError):
            state.observe(0, 0, ConditionStatus.VERIFIED, 4)
        self.assertEqual(state.current(0, 0), ConditionStatus.UNKNOWN)


if __name__ == '__main__':
    unittest.main()
