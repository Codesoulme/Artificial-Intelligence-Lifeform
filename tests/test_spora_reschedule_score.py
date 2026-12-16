from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts import audit_spora_reschedule as trial
from scripts.score_spora_reschedule import grade


class RescheduleScoreTests(unittest.TestCase):
    def setUp(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/'ui.json'
            cuts = trial.collect(path)
            self.rows = trial.questions(path, cuts)
            with self.assertRaisesRegex(ValueError, 'divergent'):
                trial.questions(path, [dict(cuts[0], ledger_head_hash=cuts[-1]['ledger_head_hash']), *cuts[1:]])
        self.meta = [dict(ended=True, status='observed', body=True) for _ in self.rows]
        self.labels = [dict(time=trial.flow.clock(row['expected']), grounded=True) for row in self.rows]

    def test_correct_time_is_not_necessarily_grounded(self):
        self.labels[0]['grounded'] = False
        self.labels[2]['time'] = '09:35'
        self.meta[4]['ended'] = False
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            grade(self.rows, self.labels, self.meta)
        self.labels[4] = None
        result = grade(self.rows, self.labels, self.meta)
        self.assertEqual(result['history'], dict(complete=4, correct=4, strict=3, pairs=1))
        self.assertEqual(result['support'], dict(complete=3, correct=2, strict=2, pairs=0))

    def test_reject_changed_question_or_shared_receipt(self):
        for field, value in [('question', self.rows[3]['question']), ('cut', 2), ('expected', 650),
                             ('action', self.rows[4]['action']), ('outcome', self.rows[6]['outcome'])]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                grade([{**self.rows[0], field:value}, *self.rows[1:]], self.labels, self.meta)
        with self.assertRaises(ValueError):
            grade(self.rows[:-1], self.labels[:-1], self.meta[:-1])
