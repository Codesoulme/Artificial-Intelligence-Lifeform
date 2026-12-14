import unittest

from scripts.deepseek_spora_write_outcome_audit import UNKNOWN_TEXT, audit_pair


def row(text, index, write, correct=False):
    return {'case': {'text': text, 'index': index, 'kind': 'negative' if index is None else 'initial'},
            'observed': {'action': 'new' if write else 'defer', 'result': {'current_write': write}},
            'score': {'correct_current_write': correct}, 'before': {'cursor': 0},
            'after': {'cursor': int(write)}}


class WriteOutcomeAuditTests(unittest.TestCase):
    def test_groups_separate_unseen_from_other_unsupported_inputs(self):
        old = [row('小李喜欢茶', 1, True, True), row(UNKNOWN_TEXT, None, True), row('小李不喜欢茶', None, False)]
        new = [old[0], row(UNKNOWN_TEXT, None, False), old[2]]
        summary, _ = audit_pair({'rows': old}, {'rows': new})
        self.assertEqual(summary['known']['guarded']['correct_write'], 1)
        self.assertEqual(summary['unseen_person']['baseline']['wrote'], 1)
        self.assertEqual(summary['unseen_person']['guarded']['wrote'], 0)
        self.assertEqual(summary['unsupported_statement']['cases'], 1)

    def test_case_mismatch_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'labels differ'):
            audit_pair({'rows': [row(UNKNOWN_TEXT, None, True)]}, {'rows': [row('其他', None, False)]})


if __name__ == '__main__':
    unittest.main()
