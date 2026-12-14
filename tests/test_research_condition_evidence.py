import io
import unittest

import torch

from spora.research_condition_evidence import ConditionEvidenceState, ConditionStatus


class ConditionEvidenceTests(unittest.TestCase):
    def test_same_candidate_and_same_requirement_are_both_needed(self):
        state = ConditionEvidenceState(2, 2)
        state.observe(0, 0, ConditionStatus.VERIFIED, 3)
        self.assertTrue(state.permits(0, 0))
        self.assertFalse(state.permits(1, 0))
        self.assertFalse(state.permits(0, 1))
        self.assertFalse(state.permits(0, 0, since=4))

    def test_correction_and_timestamp_survive_a_checkpoint(self):
        state = ConditionEvidenceState(2, 2)
        state.observe(0, 0, ConditionStatus.VERIFIED, 3)
        state.observe(0, 0, ConditionStatus.DENIED, 5)
        stream = io.BytesIO()
        torch.save(state.state_dict(), stream)
        stream.seek(0)
        restored = ConditionEvidenceState(2, 2)
        restored.load_state_dict(torch.load(stream, weights_only=True))
        self.assertFalse(restored.observe(0, 0, ConditionStatus.VERIFIED, 4))
        self.assertEqual(restored.resolve(0, 0), ConditionStatus.DENIED)
        self.assertEqual(restored.resolve(1, 0), ConditionStatus.UNKNOWN)

    def test_replays_are_idempotent_and_same_tick_conflicts_surface(self):
        state = ConditionEvidenceState(2, 2)
        self.assertTrue(state.observe(0, 0, ConditionStatus.VERIFIED, 3))
        self.assertFalse(state.observe(0, 0, ConditionStatus.VERIFIED, 3))
        with self.assertRaises(ValueError):
            state.observe(0, 0, ConditionStatus.DENIED, 3)
        self.assertTrue(state.permits(0, 0))


if __name__ == '__main__':
    unittest.main()
