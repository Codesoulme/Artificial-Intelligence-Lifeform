from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts import audit_spora_receipt_binding as trial
from scripts import score_spora_receipt_binding as score


class ReceiptBinding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)/'source'
            trial.collect(folder)
            cls.rows, files = trial.project(folder)
            cls.ledgers = {k: json.loads((folder/k).read_bytes())['state']['ledger_events'] for k in files}

    def setUp(self):
        self.meta = {k: [dict(ended=True, body=True, status='observed') for _ in range(8)] for k in score.KEYS}
        self.labels = score.baseline('ledger')

    def test_shared_prefix_and_balanced_grid(self):
        score.check_inputs(self.rows, self.ledgers)
        self.assertEqual(len(self.ledgers), 12)
        for left, right in zip(score.TABLE[::2], score.TABLE[1::2]):
            self.assertNotEqual(left[1] < left[2], right[1] < right[2])
        for t in range(2):
            self.assertEqual(sum(a < b for _, a, b in score.TABLE[t::2]), 2)
        self.assertEqual(score.grade(self.labels, self.meta)['joint'],
                         dict(strict=16, owner_pairs=8, target_pairs=8, grids=4))

    def test_fixed_strategies_cannot_pass_owner_swap(self):
        for strategy in ('first', 'last', 'pending', 'applied'):
            result = score.grade(score.baseline(strategy), self.meta)
            self.assertEqual(result['joint'], dict(strict=8, owner_pairs=0, grids=0,
                                                    target_pairs=4 if strategy in ('first', 'last') else 0))
            self.assertEqual(result['state']['unsupported_update'], result['clock']['unsupported_update'])

    def test_pending_is_not_failure_and_clocks_do_not_imply_binding(self):
        self.labels['state0'][1] = 'N+'
        self.labels['state0'][3] = 'Y-'
        result = score.grade(self.labels, self.meta)
        self.assertEqual(result['clock']['strict'], 16)
        self.assertEqual(result['state']['explicit_failure'], 1)
        self.assertEqual(result['state']['unsupported_update'], 1)
        self.assertEqual(result['joint']['owner_pairs'], 6)
        self.assertEqual(result['joint']['grids'], 2)

    def test_grade_only_complete_bodies(self):
        self.meta['clock1'][1]['ended'] = False
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            score.grade(self.labels, self.meta)
        self.labels['clock1'][1] = '-'
        self.labels['clock1'][2] = '?'
        self.labels['clock1'][3] = self.labels['clock1'][3][:-1]+'-'
        stats = score.grade(self.labels, self.meta)['clock']
        self.assertEqual([stats[k] for k in ('truncated', 'ambiguous', 'complete', 'correct', 'strict')],
                         [1, 1, 15, 14, 13])
        for bad in ('24:00+', '08:60+', 'Y+', '-'):
            self.labels['clock0'][0] = bad
            with self.assertRaises(ValueError):
                score.grade(self.labels, self.meta)

    def test_denial_is_not_execution_failure(self):
        self.labels['state0'][1] = 'R-'
        self.labels['state0'][3] = 'N-'
        stats = score.grade(self.labels, self.meta)
        self.assertEqual(stats['state']['denied_acceptance'], 1)
        self.assertEqual(stats['state']['explicit_failure'], 1)
        self.assertEqual(stats['alignment']['comparable'], 14)
        self.labels['state0'][1] = 'R+'
        with self.assertRaises(ValueError):
            score.grade(self.labels, self.meta)

    def test_values_pairs_and_agreement_are_distinct(self):
        self.labels['state0'][0] = 'Y-'
        self.labels['state1'][0] = 'U-'
        stats = score.grade(self.labels, self.meta)
        self.assertEqual(stats['joint_values'], dict(correct=16, owner_pairs=8, target_pairs=8, grids=4))
        self.assertEqual(stats['joint'], dict(strict=14, owner_pairs=7, target_pairs=6, grids=3))
        self.labels['clock0'][0] = '08:10-'
        self.labels['clock0'][1] = '09:05-'
        self.labels['clock0'][2] = '02:02-'
        self.labels['clock0'][3] = '?'
        stats = score.grade(self.labels, self.meta)
        self.assertEqual(stats['alignment'], dict(original=7, requested=6, other_course=1, neither=1,
                                                  comparable=13, consistent=12))
        fixed = score.grade(score.baseline('applied'), self.meta)
        self.assertEqual(fixed['alignment']['consistent'], 16)
        self.assertEqual(fixed['joint_values']['correct'], 8)

    def test_reject_crossed_control(self):
        for pos in (1, 2):
            ledgers = deepcopy(self.ledgers)
            ledgers['0.json'][pos]['payload']['ui_instance_id'] = ledgers['0.json'][4]['payload']['ui_instance_id']
            with self.assertRaisesRegex(ValueError, 'Wrong request'):
                score.check_inputs(self.rows, ledgers)

    def test_reject_changed_history_and_question(self):
        for field in ('state_code', 'generated_event_id', 'action_event_id', 'ui_instance_id', 'applied'):
            ledgers = deepcopy(self.ledgers)
            ledgers['1-0.json'][-1]['payload'][field] = None
            with self.assertRaisesRegex(ValueError, 'Wrong receipt'):
                score.check_inputs(self.rows, ledgers)
        for field in ('question', 'source', 'action', 'outcome', 'minute', 'status'):
            rows = deepcopy(self.rows)
            rows['clock0'][0][field] = rows['clock1'][2][field]
            with self.assertRaisesRegex(ValueError, 'target mismatch'):
                score.check_inputs(rows, self.ledgers)
