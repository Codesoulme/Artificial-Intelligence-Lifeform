import unittest

from scripts.rescore_spora_constraint_guard import rescore


class RescoreConstraintGuardTests(unittest.TestCase):
    def test_guard_rescores_raw_failure(self):
        result = {
            'rows': [{
                'id': 'x',
                'response_answer': '关闭燃气。检查插座。',
            }]
        }
        development = {
            'preferences': [{
                'id': 'x',
                'state': {
                    'active': [
                        {'family': 'numbered_items', 'value': 2},
                        {'family': 'ends_with', 'value': '请确认'},
                    ],
                    'revoked': [],
                },
            }]
        }
        output = rescore(result, development)
        self.assertTrue(output['rows'][0]['guarded_response_passed'])
        self.assertEqual(output['guarded_response_passed'], 1)


if __name__ == '__main__':
    unittest.main()
