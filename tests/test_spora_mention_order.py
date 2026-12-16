import unittest

from scripts import probe_spora_mention_order as experiment


class MentionTests(unittest.TestCase):
    def setUp(self):
        self.rows = list(experiment.rows())
        self.held = self.rows[64:]

    def test_targets_from_question_wording(self):
        fit = [r for r in self.rows if r['fit']]
        self.assertEqual(len(fit), 32)
        self.assertTrue({n for r in fit for n in r['names']}.isdisjoint(n for r in self.held for n in r['names']))
        for row in self.rows:
            a, b = row['names']
            question = row['question']
            self.assertLess(question.index(a), question.index(b))
            if '我问的' in question:
                first = '我问的是'+a in question
            elif '想查' in question:
                first = '我想查'+a in question
            else:
                first = (a+'那场我要去' in question) == ('我要去的那场' in question)
            self.assertEqual(row['target'], 0 if first else 1)

    def test_constant_order_and_ignoring_final_clause_fail_pairs(self):
        correct = [r['target'] for r in self.held]
        truth = experiment.metrics(self.held, correct)
        self.assertEqual(truth['question_flip'], 16)
        for row in truth['forms']:
            self.assertEqual(row, dict(correct=16, polarity=8, swap=8, equal_length=8))
        fixed = experiment.metrics(self.held, [0]*64)
        self.assertTrue(all(r['polarity'] == r['swap'] == 0 for r in fixed['forms']))
        local = experiment.metrics(self.held, [r['polarity'] for r in self.held])
        self.assertEqual(local['question_flip'], 0)
        self.assertEqual([r['correct'] for r in local['forms']], [16, 16, 16, 0])
        with self.assertRaises(ValueError):
            experiment.metrics(self.held[::-1], correct)

    def test_no_feature_signal_cannot_pass(self):
        result = experiment.evaluate(self.rows, experiment.torch.zeros(128, 1536))
        self.assertFalse(result['passed'])
        self.assertFalse(any(r['correct'] for r in result['probe']['forms']))
