import io
import unittest

import torch

from scripts.audit_spora_numeric_exceptions import lexical, make_row
from spora.research_numeric_conditions import NumericInterval
from spora.research_numeric_exceptions import NumericExceptionState, ScopeUpdate
from spora.research_numeric_preference import CandidateVerdict as Verdict, RequirementStrength as Strength


def state_with_shortfalls():
    state=NumericExceptionState(2,2)
    for candidate in (0,1):
        for field in (0,1):
            state.observations.record(candidate,field,NumericInterval(4400,4400),1)
    for field in (0,1):
        state.revise(field,2,threshold=4500,strength=Strength.MANDATORY)
    return state


class NumericExceptionTests(unittest.TestCase):
    def test_authorization_is_classified_as_an_exception_scoped_to_one_address(self):
        state=state_with_shortfalls()
        self.assertTrue(state.authorize(0,0,3,rule_revision=2,evidence_revision=1))
        self.assertFalse(state.has_exception(1,0))
        self.assertFalse(state.has_exception(0,1))
        self.assertEqual(state.assess_candidate(0,0),Verdict.BLOCKED)
        self.assertEqual(int(state.strength[0]),Strength.MANDATORY)

    def test_a_changed_rule_does_not_inherit_the_exception(self):
        state=state_with_shortfalls()
        state.authorize(0,0,3,rule_revision=2,evidence_revision=1)
        state.revise(0,4,strength=Strength.PREFERRED)
        self.assertFalse(state.has_exception(0,0))
        state.revise(0,5,strength=Strength.MANDATORY)
        self.assertFalse(state.authorize(0,0,6,rule_revision=2,evidence_revision=1))
        self.assertFalse(state.has_exception(0,0))

    def test_missing_evidence_invalidates_previous_confirmation(self):
        state=state_with_shortfalls()
        state.authorize(0,0,3,rule_revision=2,evidence_revision=1)
        state.observations.unverified(0,0,4)
        self.assertFalse(state.has_exception(0,0))
        self.assertFalse(state.authorize(0,0,5,rule_revision=2,evidence_revision=4))
        self.assertEqual(state.assess_candidate(0,0),Verdict.NEEDS_EVIDENCE)
        state.observations.record(0,0,NumericInterval(4300,4300),6)
        self.assertFalse(state.authorize(0,0,7,rule_revision=2,evidence_revision=1))
        self.assertTrue(state.authorize(0,0,7,rule_revision=2,evidence_revision=6))

    def test_consumed_exception_does_not_reappear_after_loading_or_retry(self):
        state=state_with_shortfalls()
        state.authorize(1,0,3,rule_revision=2,evidence_revision=1)
        self.assertTrue(state.consume(1,0,4))
        self.assertFalse(state.authorize(1,0,3,rule_revision=2,evidence_revision=1))
        payload=io.BytesIO()
        torch.save(state.state_dict(),payload)
        payload.seek(0)
        restored=NumericExceptionState(2,2)
        restored.load_state_dict(torch.load(payload,weights_only=True))
        self.assertFalse(restored.has_exception(1,0))
        self.assertFalse(restored.authorize(1,0,4,rule_revision=2,evidence_revision=1))


    def test_topic_clauses_do_not_transfer_a_price_exception_to_rating(self):
        text='评分这一项，白沙馆可以破例。'
        row=make_row('test','test',text,'白沙馆','白沙馆',ScopeUpdate.CANDIDATE_ONLY)
        self.assertEqual(lexical(row),ScopeUpdate.CANDIDATE_ONLY)
        ambiguous=dict(row,text='说到评分，预算可以为白沙馆破例。')
        self.assertEqual(lexical(ambiguous),ScopeUpdate.UNRESOLVED)


if __name__ == '__main__':
    unittest.main()
