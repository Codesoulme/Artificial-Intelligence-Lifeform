import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import score_spora_count_status as scores


class CountScoreTests(unittest.TestCase):
    def setUp(self):
        self.review = dict(source='synthetic_project_review', plan='p', result='r',
                           labels=[['00', '00', '10', '11', '11', '00', '00', '--'] for _ in range(4)])
        result = dict(protocol=dict(plan='p'), files={}, summary={})
        rows = []
        self.data = {'result.json': result, 'plan.json': dict(rows=rows)}
        for i in range(4):
            key = f'output-{i+1}.json'
            result['files'][key] = str(i)
            result['summary'][key] = [dict(length=1, ended=j != 7, body=True, status='observed') for j in range(8)]
            rows.append([dict(prompt=f'{i//2 if j == 3 else i}:{0 if j == 5 else j}') for j in range(8)])
            self.data[key] = dict(sequences=[[0 if j == 5 else j] for j in range(8)])

    def score(self):
        with patch.object(scores, 'pinned', side_effect=lambda path, _: self.data[path.name]):
            return scores.summarize(Path('.'), self.review)

    def test_count_repeated_inputs_once(self):
        report = self.score()
        self.assertEqual(report['all'], dict(n=32, correct=12, strict=8, incomplete=4))
        self.assertEqual(report['unique'], dict(n=26, correct=10, strict=6, incomplete=4))

    def test_cross_stream_sequence_and_within_stream_label_must_match(self):
        self.data['output-2.json']['sequences'][3] = [99]
        with self.assertRaisesRegex(ValueError, 'Repeated'):
            self.score()
        self.data['output-2.json']['sequences'][3] = [3]
        self.review['labels'][0][5] = '10'
        with self.assertRaisesRegex(ValueError, 'Repeated'):
            self.score()

    def test_cannot_credit_truncation_or_change_plan(self):
        self.review['labels'][2][7] = '11'
        with self.assertRaisesRegex(ValueError, 'label'):
            self.score()
        self.review['plan'] = 'other'
        with self.assertRaisesRegex(ValueError, 'plan'):
            self.score()
