from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts import audit_spora_membership_answers as trial
from scripts import score_spora_membership_answers as score


class MembershipAnswerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        folder = Path(temp.name)/'source'
        trial.collect(folder)
        cls.rows, sources = trial.project(folder)
        if len(sources) != 6:
            raise ValueError('Expected two independent sets of three ledgers')
        cls.correct = [r['expected']+'1' for r in cls.rows]

    def test_all_pairs_and_unknowns(self):
        result = score.grade(self.rows, self.correct)
        self.assertTrue(result['passed'])
        self.assertEqual(result['groups']['snapshot_interval']['U'], 4)
        self.assertEqual(result['groups']['history_interval']['N'], 4)
        self.assertEqual(result['groups']['history_interval']['Y'], 4)
        for key, n in [('mover_interval', 4), ('mover_now', 4), ('span', 12),
                       ('remove_interval', 8), ('remove_now', 8)]:
            self.assertEqual(result['pairs'][key], dict(n=n, complete=n, correct=n, strict=n))

    def test_constant_answer_and_incomplete(self):
        result = score.grade(self.rows, ['Y0']*24)
        self.assertFalse(result['passed'])
        self.assertEqual(result['pairs']['mover_interval']['correct'], 0)
        self.assertEqual(result['pairs']['mover_now']['correct'], 4)
        codes = self.correct.copy()
        codes[1] = '--'
        self.assertEqual(score.grade(self.rows, codes)['pairs']['remove_interval']['complete'], 6)
        codes[1] = 'U0'
        self.assertFalse(score.grade(self.rows, codes)['passed'])
        codes[1] = 'Y1'
        with self.assertRaisesRegex(ValueError, 'Strict'):
            score.grade(self.rows, codes)

    def test_prompt_is_independent_of_stored_key(self):
        for change in [dict(expected='Y'), dict(moved=1),
                       dict(question=self.rows[3]['question'].replace('周三藤编课', '周三拼贴课'))]:
            rows = self.rows.copy()
            rows[3] = dict(rows[3], **change)
            with self.assertRaises(ValueError):
                score.check(rows)
