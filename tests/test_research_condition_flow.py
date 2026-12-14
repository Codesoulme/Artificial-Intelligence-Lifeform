import unittest

from spora.research_condition_evidence import ConditionStatus
from spora.research_condition_flow import ConditionRegistry, NO_UPDATE, write_assessments
from spora.research_evidence_qualification import AssessedConditionState, Assessment


class ConditionFlowTests(unittest.TestCase):
    def test_scope_requires_both_terms_and_keeps_punctuated_addresses_separate(self):
        registry = ConditionRegistry(('青柜', '白柜'), ('钥匙核对', '封条签审'))
        clauses = registry.clauses('青柜的钥匙核对已通过；白柜的封条签审被拒。')
        self.assertEqual([clause.address for clause in clauses], [(0, 0), (1, 1)])
        self.assertIsNone(registry.address('青柜和白柜的钥匙核对通过了'))
        self.assertIsNone(registry.address('请问钥匙核对是否通过'))

    def test_no_update_and_recheck_have_different_effects_on_old_evidence(self):
        state = AssessedConditionState(1, 1)
        address = (0, 0)
        write_assessments(state, [(address, Assessment.VERIFIED)], 2)
        self.assertEqual(write_assessments(state, [(address, NO_UPDATE)], 3), {})
        self.assertEqual(state.current(*address), ConditionStatus.VERIFIED)
        write_assessments(state, [(address, Assessment.UNVERIFIED)], 4)
        self.assertEqual(state.resolve(*address), ConditionStatus.VERIFIED)
        self.assertEqual(state.current(*address), ConditionStatus.UNKNOWN)
        self.assertEqual(write_assessments(state, [(address, Assessment.VERIFIED)], 3), {})

    def test_same_tick_and_invalid_addresses_do_not_partially_change_records(self):
        state = AssessedConditionState(2, 2)
        address, other = (0, 0), (1, 0)
        write_assessments(state, [(address, Assessment.VERIFIED)], 2)
        changes = write_assessments(state, [(address, Assessment.DENIED), (other, Assessment.VERIFIED)], 2)
        self.assertEqual(changes, {other: Assessment.VERIFIED})
        self.assertEqual(state.current(*address), ConditionStatus.VERIFIED)
        with self.assertRaises(IndexError):
            write_assessments(state, [(address, Assessment.RETRACTED), ((2, 0), Assessment.DENIED)], 3)
        self.assertEqual(state.current(*address), ConditionStatus.VERIFIED)
        changes = write_assessments(state, [(address, Assessment.DENIED), (address, Assessment.VERIFIED)], 3)
        self.assertEqual(changes, {})


if __name__ == '__main__':
    unittest.main()
