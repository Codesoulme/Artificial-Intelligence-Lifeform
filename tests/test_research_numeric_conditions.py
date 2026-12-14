import io
import unittest

import torch

from scripts.audit_spora_numeric_conditions import candidate_score, requirement
from spora.research_condition_evidence import ConditionStatus as Status
from spora.research_numeric_conditions import NumericConditionState, NumericInterval


class NumericConditionTests(unittest.TestCase):
    def test_open_boundary_and_uncertain_interval(self):
        self.assertEqual(NumericInterval(4500,4500).minimum(4500), Status.VERIFIED)
        self.assertEqual(NumericInterval(4500,4500).minimum(4500,inclusive=False), Status.DENIED)
        self.assertEqual(NumericInterval(4400,4600).minimum(4500), Status.UNKNOWN)

    def test_requirement_strength_and_score_scope(self):
        self.assertEqual(requirement('最好评分4.5分以上'), (4500,True,'preference'))
        self.assertEqual(requirement('评分必须高于4.5分'), (4500,False,'mandatory'))
        self.assertIsNone(requirement('步行时间至少4.5分'))
        names=('白榆旅馆','青杏旅馆')
        text='白榆旅馆没有查到评分，青杏旅馆评分4.8分。'
        self.assertIsNone(candidate_score(text,names[0],names))
        self.assertEqual(candidate_score(text,names[1],names), NumericInterval(4800,4800))
        self.assertEqual(requirement('请找一家4.5分以上的高档型酒店'), (4500,True,'unspecified'))
        text='白榆旅馆怎么样？白榆旅馆评分4.5分以上，青杏旅馆评分4.8分。'
        self.assertEqual(candidate_score(text,names[0],names), NumericInterval(4500,5000))
        self.assertEqual(candidate_score(text,names[0],names).minimum(4500,inclusive=False), Status.UNKNOWN)

    def test_reloaded_state_preserves_last_score_without_reusing_it_as_current(self):
        state=NumericConditionState(2,1)
        state.record(0,0,NumericInterval(4500,4500),3)
        state.record(1,0,NumericInterval(4400,4400),3)
        state.unverified(0,0,5)
        payload=io.BytesIO()
        torch.save(state.state_dict(),payload)
        payload.seek(0)
        fresh=NumericConditionState(2,1)
        fresh.load_state_dict(torch.load(payload,weights_only=True))
        self.assertEqual(fresh.check_minimum(0,0,4500),Status.UNKNOWN)
        self.assertEqual(fresh.check_minimum(0,0,4500,fresh=False),Status.VERIFIED)
        self.assertEqual(fresh.check_minimum(1,0,4500),Status.DENIED)
        self.assertFalse(fresh.record(0,0,NumericInterval(4600,4600),4))

    def test_repeated_measurements_cannot_silently_change_the_value(self):
        state=NumericConditionState(1,1)
        self.assertTrue(state.record(0,0,NumericInterval(4700,4700),3))
        self.assertFalse(state.record(0,0,NumericInterval(4700,4700),3))
        with self.assertRaises(ValueError):
            state.record(0,0,NumericInterval(4500,4500),3)
        self.assertEqual(state.check_minimum(0,0,4700),Status.VERIFIED)


if __name__ == '__main__':
    unittest.main()
