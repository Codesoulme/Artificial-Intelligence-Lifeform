from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts import audit_spora_reschedule_cross as trial
from scripts import score_spora_reschedule_cross as score


class CrossTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.folder = Path(tmp.name)/'source'
        trial.collect(cls.folder)
        cls.rows, cls.sources = trial.project(cls.folder)

    def setUp(self):
        expected = score.check_inputs(self.rows)
        self.labels = {k: [expected[k, i]+'+' for i in range(8)] for k in self.rows}
        self.meta = {k: [dict(ended=True, status='observed', body=True) for _ in group]
                     for k, group in self.rows.items()}

    def test_oracle_and_balanced_directions(self):
        self.assertEqual(len(self.sources), 16)
        result = score.grade(self.rows, self.labels, self.meta)
        self.assertEqual(result['all_four'], 8)
        for key, count in [('own', 16), ('unrelated', 16), ('owner', 8), ('order', 16), ('support', 4)]:
            self.assertEqual(result[key], dict(total=count, two_times=count, correct=count, strict=count,
                                               unchanged=count if key in ('unrelated', 'order') else 0))
        for direction in ('earlier', 'later'):
            self.assertEqual(result['direction'][direction]['strict'], 8)

    def test_always_old_not_credited_for_stale_stability(self):
        for key in score.MASKS:
            self.labels[key] = list(self.labels['00'])
        result = score.grade(self.rows, self.labels, self.meta)
        self.assertEqual(result['own']['strict'], 0)
        self.assertEqual(result['unrelated']['unchanged'], 16)
        self.assertEqual(result['unrelated']['strict'], 8)
        self.assertEqual(result['owner']['strict'], 0)
        self.assertEqual(result['all_four'], 0)

    def test_unfinished_ambiguous_and_unsupported_are_distinct(self):
        self.labels['00'][0] = '08:25-'
        self.labels['00'][1] = '?'
        self.meta['00'][2]['ended'] = False
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            score.grade(self.rows, self.labels, self.meta)
        self.labels['00'][2] = '-'
        result = score.grade(self.rows, self.labels, self.meta)
        self.assertEqual(result['groups']['00'], dict(total=8, complete=7, correct=6, strict=5))
        self.assertEqual(result['own']['two_times'], 14)
        self.assertEqual(result['own']['strict'], 13)
        self.assertEqual(result['own']['correct'], 14)
        self.assertEqual(result['direction']['later']['strict'], 6)
        self.assertEqual(result['direction']['earlier']['strict'], 7)

    def test_reject_wrong_sources_or_shifted_answers(self):
        for field in ('expected', 'question', 'source', 'support', 'action', 'outcome'):
            changed = deepcopy(self.rows)
            changed['00'][0][field] = self.rows['10'][2][field]
            with self.subTest(field=field), self.assertRaises(ValueError):
                score.check_inputs(changed)
        for key in ('00', 'support'):
            with self.assertRaises(ValueError):
                score.grade(self.rows, dict(self.labels, **{key: self.labels[key][1:]}), self.meta)
        self.labels['01'][0] = '24:60+'
        with self.assertRaisesRegex(ValueError, 'Invalid time'):
            score.grade(self.rows, self.labels, self.meta)

    def test_reject_another_fork_even_if_both_are_valid(self):
        with TemporaryDirectory() as tmp:
            from shutil import copytree, copyfile
            other = copytree(self.folder, Path(tmp)/'source')
            copyfile(other/'01-10.json', other/'00-10.json')
            with self.assertRaisesRegex(ValueError, 'prefix'):
                trial.project(other)
