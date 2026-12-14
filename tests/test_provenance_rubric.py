import unittest

from scripts.audit_provenance_rubric import aggregate


class ProvenanceRubricTests(unittest.TestCase):
    def test_aggregates_fact_and_route_coverage(self):
        events = [{
            'kind': 'value_experience',
            'provenance_route': 'memory_copy',
            'provenance_usage': {
                'per_evidence': [{
                    'fact_id': 'base_model',
                    'coverage': 1.0,
                    'exact': True,
                }],
            },
        }, {
            'kind': 'value_experience',
            'provenance_route': 'memory_soft',
            'provenance_usage': {
                'per_evidence': [{
                    'fact_id': 'base_model',
                    'coverage': 0.1,
                    'exact': False,
                }],
            },
        }]
        summary = aggregate(events)
        self.assertEqual(summary['facts']['base_model'], {
            'observations': 2,
            'exact_rate': 0.5,
            'threshold_rate': 0.5,
            'mean_coverage': 0.55,
        })
        self.assertEqual(
            summary['routes']['memory_copy']['exact_rate'],
            1.0,
        )


if __name__ == '__main__':
    unittest.main()
