import unittest

from scripts.deepseek_spora_history_contamination_rescore import rescore


class HistoryContaminationRescoreTests(unittest.TestCase):
    def test_repeat_with_unchanged_current_value_still_counts_history(self):
        row = {'case': {'index': None, 'group': 'nonperson'},
               'observed': {'action': 'repeat', 'result': {'current_write': False, 'history_time': 2}},
               'before': {'cursor': 2}, 'after': {'cursor': 3}, 'file_changed': True}
        result = rescore([row])['nonperson']
        self.assertEqual(result['false_current_writes'], 0)
        self.assertEqual(result['false_history_recorded'], 1)
        self.assertEqual(result['cursor_changed'], 1)
        self.assertEqual(result['file_changed'], 1)

    def test_incomplete_file_evidence_is_rejected(self):
        row = {'case': {'index': None, 'group': 'nonperson'}, 'observed': {'result': {}},
               'before': {'cursor': 0}, 'after': {'cursor': 0}}
        with self.assertRaisesRegex(ValueError, 'file comparison'):
            rescore([row])


if __name__ == '__main__':
    unittest.main()
