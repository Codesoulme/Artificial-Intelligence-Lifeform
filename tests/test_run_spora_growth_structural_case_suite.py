import unittest

from scripts.run_spora_growth_structural_case_suite import score_probe


class RunSporaGrowthStructuralCaseSuiteTests(unittest.TestCase):
    def test_positive_probe_requires_exact_evidence_and_answer_fragment(self):
        probe = {
            'expected_evidence': {
                'relation': 'residence',
                'temporal': 'current',
                'fact_text': '住在澄湾市白榆里',
            },
            'required_answer_fragments': ['白榆里'],
        }
        result = {
            'answer': '目前住在澄湾市白榆里。',
            'structural_evidence': {
                'relation_label': 'residence',
                'relation_temporal': 'current',
                'fact_text': '住在澄湾市白榆里',
            },
        }

        self.assertTrue(score_probe(probe, result)['passed'])
        result['structural_evidence']['key'] = 10
        self.assertFalse(score_probe(probe, result, entity_key=6)['passed'])

    def test_positive_probe_rejects_wrong_time_even_with_matching_text(self):
        probe = {
            'expected_evidence': {
                'relation': 'residence',
                'temporal': 'past',
                'fact_text': '住在澄湾市白榆里',
            },
            'required_answer_fragments': ['白榆里'],
        }
        result = {
            'answer': '目前住在澄湾市白榆里。',
            'structural_evidence': {
                'relation_label': 'residence',
                'relation_temporal': 'current',
                'fact_text': '住在澄湾市白榆里',
            },
        }

        self.assertFalse(score_probe(probe, result)['passed'])

    def test_negative_probe_requires_no_structural_evidence(self):
        probe = {'expected_evidence': None, 'required_answer_fragments': []}

        self.assertTrue(score_probe(probe, {'answer': '不清楚。'})['passed'])
        self.assertIsNone(score_probe(probe, {'answer': '我猜是杭州。'})['answer_ok'])
        self.assertFalse(score_probe(probe, {
            'answer': '不清楚。',
            'structural_evidence': {'fact_text': 'unexpected fact'},
        })['passed'])


if __name__ == '__main__':
    unittest.main()
