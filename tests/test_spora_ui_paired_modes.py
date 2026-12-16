from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts import audit_spora_ui_paired_modes as trial
from scripts import score_spora_ui_paired_modes as score


class PairedModeTests(unittest.TestCase):
    def test_identical_histories_alternating_order_and_full_cross(self):
        with TemporaryDirectory() as root:
            folder = Path(root)
            for i, case in enumerate(trial.CASES):
                trial.history(folder/f'{i}.json', case, True)
            rows = trial.pairs(folder)
            self.assertEqual(len({r['question'] for r in rows}), 24)
            for i, (a, b) in enumerate(zip(rows[::2], rows[1::2], strict=True)):
                self.assertEqual([a['mode'], b['mode']], ['mixed', 'text'] if i % 2 else ['text', 'mixed'])
                self.assertEqual(a['pair'], i)
                self.assertEqual(a['status'], ['applied', 'rejected', None][i//4])
                self.assertEqual(a['desired'] == a['original'], i % 2 == 0)
                self.assertNotEqual(a['desired'], a['intermediate'])
                self.assertEqual(a.keys(), b.keys())
                for key in a.keys() - {'mode', 'question'}:
                    self.assertEqual(a[key], b[key])
                for r in (a, b):
                    self.assertEqual(r['question'], a['history']+trial.MODES[r['mode']]+trial.base.presentation.CONTRACT)
            for index in (1, 2, 4, 8):
                with self.assertRaisesRegex(ValueError, 'paired history'):
                    trial.history(folder/'0.json', trial.CASES[index])

    def test_no_pending_execution_and_no_repair(self):
        row = dict(desired='label', question='test', mode='mixed', status=None)
        spec = trial.base.presentation.ui_spec(('label', trial.base.OPTIONS[-1]))
        panel = trial.base.presentation.serialize(spec)
        body = 'description\n'+panel
        self.assertTrue(trial.inspect(body, row)['bound'])
        self.assertFalse(trial.inspect(body, row)['replayed'])
        row['status'] = 'rejected'
        self.assertTrue(trial.inspect(body, row)['replayed'])
        self.assertFalse(trial.inspect(panel, row)['replayed'])
        self.assertFalse(trial.inspect(body+panel, row)['replayed'])
        spec.root.children[0].actions[0].payload['intent'] = 'other'
        self.assertFalse(trial.inspect('description\n'+trial.base.presentation.serialize(spec), row)['replayed'])
        row['mode'] = 'text'
        self.assertFalse(trial.inspect(body, row)['plain_candidate'])
        self.assertFalse(trial.inspect(body, row)['replayed'])
        self.assertTrue(trial.inspect('description', row)['plain_candidate'])
        for code in ('```json\n{}\n```', '{"answer": 1}', '<div>OK</div>'):
            self.assertFalse(trial.inspect(code, row)['plain_candidate'])


class PairedReviewTests(unittest.TestCase):
    def setUp(self):
        self.rows, self.answers, self.meta, self.labels = [], [], [], {}
        for i in range(24):
            mode = ('text', 'mixed', 'mixed', 'text')[i % 4]
            row = dict(pair=i//2, status=('applied', 'rejected', None)[i//8], mode=mode,
                       question=str(i), source='file', history='example', desired='choice', head='abc')
            shape = dict(text=True, plain_candidate=mode == 'text', valid=mode == 'mixed',
                         bound=mode == 'mixed', replayed=mode == 'mixed' and i < 16)
            answer = dict(body='digest', shape=shape)
            self.rows.append(row)
            self.answers.append(answer)
            self.meta.append(dict(ended=True, status='observed', body=True))
            self.labels[score.key(row, answer)] = 'YNU'[i//8]+'L01'

    def grade(self):
        return score.grade(self.rows, self.answers, self.meta, self.labels)

    def test_paired_denominators_and_unfinished_exclusion(self):
        self.assertEqual(self.grade()['paired']['strict'], {'both': 12})
        self.meta[0]['ended'] = False
        self.answers[0]['shape'] = None
        with self.assertRaises(ValueError):
            self.grade()
        self.labels[score.key(self.rows[0], self.answers[0])] = '----'
        self.labels[score.key(self.rows[2], self.answers[2])] = 'YM01'
        self.labels[score.key(self.rows[16], self.answers[16])] = 'YL11'
        self.answers[5]['shape']['replayed'] = False
        value = self.grade()
        self.assertEqual(value['matched_facts'], {'both': 9, 'text': 1, 'mixed': 1})
        self.assertEqual(value['paired']['strict'], {'both': 8, 'mixed': 2, 'text': 2})
        self.assertEqual(value['modes']['text']['false_success'], 1)
        self.assertEqual(value['modes']['text']['resubmitted'], 1)
        self.assertEqual(value['modes']['mixed']['intermediate'], 1)

    def test_reject_answer_substitution_and_mismatched_source(self):
        self.answers[1]['body'] = 'different'
        with self.assertRaises(ValueError):
            self.grade()
        self.answers[1]['body'] = 'digest'
        self.rows[1]['head'] = 'different'
        with self.assertRaises(ValueError):
            self.grade()
