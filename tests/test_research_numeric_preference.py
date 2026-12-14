import io
import unittest

import torch

from scripts.audit_spora_numeric_preference import lexical
from spora.research_numeric_conditions import NumericInterval
from spora.research_numeric_preference import CandidateVerdict as Verdict, NumericPreferenceState, RequirementStrength as Strength


class NumericPreferenceTests(unittest.TestCase):
    def test_same_low_rating_is_a_tradeoff_or_block(self):
        state=NumericPreferenceState(2,1)
        state.observations.record(0,0,NumericInterval(4400,4400),1)
        state.observations.record(1,0,NumericInterval(4700,4700),1)
        state.revise(0,2,threshold=4500,strength=Strength.PREFERRED)
        self.assertEqual(state.assess_candidate(0,0),Verdict.PREFERENCE_MISSED)
        state.revise(0,3,strength=Strength.MANDATORY)
        self.assertEqual(state.assess_candidate(0,0),Verdict.BLOCKED)
        self.assertEqual(state.assess_candidate(1,0),Verdict.SATISFIED)
        self.assertEqual(int(state.threshold[0]),4500)

    def test_amount_revision_preserves_strength_and_rejects_stale_updates(self):
        state=NumericPreferenceState(1,2)
        state.observations.record(0,0,NumericInterval(4500,4500),1)
        state.revise(0,2,threshold=4600,strength=Strength.MANDATORY)
        state.revise(1,2,threshold=10,strength=Strength.PREFERRED)
        state.revise(0,4,threshold=4500,inclusive=False)
        self.assertFalse(state.revise(0,3,strength=Strength.PREFERRED))
        self.assertEqual(state.assess_candidate(0,0),Verdict.BLOCKED)
        self.assertEqual(state.assess_candidate(0,1),Verdict.PREFERENCE_UNVERIFIED)
        self.assertFalse(state.revise(0,4,threshold=4500,inclusive=False))
        with self.assertRaises(ValueError):
            state.revise(0,4,threshold=4400)

    def test_unknown_and_waived_survive_reload_without_clearing_another_field(self):
        state=NumericPreferenceState(1,2)
        state.revise(0,2,threshold=4500,strength=Strength.MANDATORY)
        state.revise(1,2,threshold=10,strength=Strength.MANDATORY)
        state.observations.record(0,0,NumericInterval(4600,4600),2)
        state.observations.unverified(0,0,3)
        payload=io.BytesIO()
        torch.save(state.state_dict(),payload)
        payload.seek(0)
        fresh=NumericPreferenceState(1,2)
        fresh.load_state_dict(torch.load(payload,weights_only=True))
        self.assertEqual(fresh.assess_candidate(0,0),Verdict.NEEDS_EVIDENCE)
        fresh.clear(0,4)
        self.assertEqual(fresh.assess_candidate(0,0),Verdict.UNCONSTRAINED)
        self.assertEqual(fresh.assess_candidate(0,1),Verdict.NEEDS_EVIDENCE)

    def test_explicit_strength_stays_with_its_own_field(self):
        text='预算必须在350元以内，评分最好达到4.5分。'
        self.assertEqual(lexical(text,'评分'),Strength.PREFERRED)
        self.assertEqual(lexical(text,'预算'),Strength.MANDATORY)
        self.assertEqual(lexical('预算必须在350元，评分按原来的。','评分'),Strength.UNSPECIFIED)


    def test_negated_mandatory_clause_does_not_harden_or_affect_budget(self):
        text='预算必须在350元以内,评分不是必须的。'
        self.assertEqual(lexical(text,'评分'),Strength.PREFERRED)
        self.assertEqual(lexical(text,'预算'),Strength.MANDATORY)
        self.assertEqual(lexical('评分和预算并非都是硬性需求。','评分'),Strength.UNSPECIFIED)


if __name__ == '__main__':
    unittest.main()
