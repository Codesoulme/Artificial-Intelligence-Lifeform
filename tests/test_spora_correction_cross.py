import unittest

from scripts import audit_spora_correction_cross as trial
from scripts import score_spora_correction_cross as score


class CrossTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.samples = []
        for case in trial.fixtures():
            events = trial.base.build(case)
            for row in trial.views(case, events):
                cls.samples.append((row, events))

    def test_display_order_is_not_ledger_order(self):
        self.assertEqual(len(self.samples), 32)
        for (a, events), (b, _) in zip(self.samples[::2], self.samples[1::2], strict=True):
            self.assertEqual(a['receipt'], b['receipt'])
            self.assertEqual(a['text'].splitlines()[:3], b['text'].splitlines()[:3][::-1])
            self.assertEqual(a['text'].splitlines()[-1], b['text'].splitlines()[-1])
            for row in (a, b):
                self.assertEqual(score.evidence(row, events), {k: row[k] for k in trial.RULES})
                self.assertEqual(row['expected'], row['current'])
            with self.assertRaises(ValueError):
                score.evidence(dict(a, text=a['text'].replace(str(a['other'])+a['unit'], '99'+a['unit'])), events)

    def test_distinguishes_all_rules(self):
        for i in range(0, 32, 8):
            rows = [r for r, _ in self.samples[i:i+8]]
            for name in trial.RULES:
                numbers = [r[name] for r in rows]
                result = trial.measures(rows, numbers)
                self.assertEqual([k for k, n in result['matches'].items() if n == 8], [name])
                if name not in ('current', 'old', 'other'):
                    self.assertEqual(result['matches']['current'], 4)
                self.assertEqual(result['reverse']['changed'], 4 if name in ('first', 'last') else 0)
                self.assertEqual(result['high']['changed'], 4 if name in ('near', 'far', 'other') else 0)
                self.assertEqual(result['swap']['changed'], 4 if name in ('first', 'last', 'current', 'old') else 0)

    def test_missing_is_not_a_stable_pair(self):
        rows = [r for r, _ in self.samples[:8]]
        answers = [None, 58, 32, None, 77, 32, 58, 11]
        result = trial.measures(rows, answers)
        self.assertEqual(result.pop('numbers'), answers)
        self.assertEqual(result['unresolved'], 2)
        self.assertEqual(result, score.recount([(rows[i], answers[i]) for i in (2, 3, 5, 1, 7, 4, 6, 0)]))
        with self.assertRaises(ValueError):
            trial.measures(rows[:-1]+rows[:1], answers)
        with self.assertRaises(ValueError):
            trial.measures(rows, answers[:-1])

    def test_input_mismatch(self):
        rows = [r for r, _ in self.samples[:8]]
        tokens = [list(str(r['first']) + str(r['other']) + str(r['last'])) for r in rows]
        trial.validate(rows, tokens)
        with self.assertRaises(ValueError):
            trial.validate(rows, tokens[:-1]+[tokens[-1]+['0']])
        with self.assertRaises(ValueError):
            trial.validate(rows, tokens[:-1]+[tokens[-2]])
        with self.assertRaises(ValueError):
            trial.validate([dict(rows[0], receipt='other'), *rows[1:]], tokens)
