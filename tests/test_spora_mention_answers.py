import unittest

from scripts import audit_spora_mention_answers as trial
from scripts import probe_spora_mention_budget as budget
from scripts import score_spora_mention_budget as independent


class NaturalMentionTests(unittest.TestCase):
    def test_independent_labels_and_order_swaps(self):
        cases = list(trial.rows())
        gold = []
        for i, row in enumerate(cases):
            context, request = row['question'].split('。')
            clauses = context.split('，')
            target, = [c.split('那场')[0] for c in clauses if ('不' in c) == ('不' in request)]
            gold.append(target)
            self.assertEqual(target, row['expected'])
            self.assertEqual(target, cases[i ^ 6]['expected'])
            self.assertNotEqual(target, cases[i ^ 1]['expected'])
            self.assertNotEqual(target, cases[i ^ 2]['expected'])
        scores = trial.grade(cases, gold, False)
        self.assertEqual(scores['pairs'], dict(order=8, query=8, statement=8))
        only_positive = trial.grade(cases, [gold[i & ~1] for i in range(16)], False)
        self.assertEqual(only_positive['pairs'], dict(order=4, query=0, statement=4))

    def test_boxed_and_unique_are_distinct(self):
        names = trial.GROUPS[0]
        text = r'航模展或灯具展。\boxed{航模展}'
        self.assertEqual(trial.select(text, names, False), 'multiple')
        self.assertEqual(trial.select(text, names, True), names[0])
        self.assertEqual(trial.select(text*2, names, True), 'multiple')
        self.assertEqual(trial.select('两场都是', names, False), 'absent')
        self.assertEqual(trial.select(None, names, True), 'incomplete')

    def test_limit_recovers_and_review_distinguishes_unfinished_pairs(self):
        with self.assertRaises(RuntimeError):
            with budget.length(768):
                self.assertEqual(budget.study.context.LIMIT, 768)
                raise RuntimeError('stopped')
        self.assertEqual(budget.study.context.LIMIT, 512)
        cases = list(trial.rows())
        gold = ''.join(str(independent.target(r)) for r in cases)
        scores = independent.metrics(cases, '?-'+gold[2:])
        self.assertEqual(scores['question'], dict(correct=7, complete=7))
        self.assertEqual(scores['order'], dict(correct=6, complete=7))
        self.assertEqual((scores['correct'], scores['ambiguous'], scores['unfinished']), (14, 1, 1))
        mixed = independent.metrics(cases, 'X0'+gold[2:])
        self.assertEqual((mixed['outside'], mixed['wrong_candidate']), (1, 1))
        cases[1]['expected'] = cases[0]['expected']
        with self.assertRaisesRegex(ValueError, 'target'):
            independent.metrics(cases, gold)
