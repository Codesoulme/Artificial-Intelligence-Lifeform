from itertools import product
import unittest

from scripts import audit_spora_asof_binding as trial


class AsOfBindingTests(unittest.TestCase):
    def setUp(self):
        self.histories = [trial.history(i) for i in range(4)]
        self.rows = [r for i, events in enumerate(self.histories) for r in trial.questions(i, events)]

    def test_reconstruct_each_answer_using_only_the_observed_prefix(self):
        orders = set()
        for i, events in enumerate(self.histories):
            names, item, unit, _ = trial.CASES[i]
            group = self.rows[i*4:i*4+4]
            self.assertEqual(len({r['question'].rsplit('\n', 1)[0] for r in group}), 1)
            self.assertEqual(len({r['expected'] for r in group}), 4)
            order = tuple(names.index(e['payload']['request']['entity']) for e in events)
            self.assertEqual(set(order[:2]), {0, 1})
            self.assertEqual(set(order[2:]), {0, 1})
            orders.add(order)
            for row in group:
                who = names[row['person']]
                cutoff = trial.DATES[row['stage']]
                prefix = events[:2 + 2*row['stage']]
                last = next(e for e in reversed(prefix) if e['payload']['request']['entity'] == who)
                req = last['payload']['request']
                self.assertEqual(req['observed'], cutoff)
                self.assertEqual(row['source'], last['event_id'])
                self.assertEqual(row['expected'], int(req['value']))
                self.assertEqual(row['receipt'], events[-1]['event_hash'])
                self.assertEqual(row['question'].splitlines()[-1],
                                 f'截至{cutoff}当天结束，登记簿上{who}在{trial.DAY}{item}的数量是多少{unit}？')
        self.assertEqual(len(orders), 4)
        self.assertEqual(len({r['question'] for r in self.rows}), 16)

    def test_four_counterfactuals_and_unscored_numbers(self):
        for row in self.rows:
            values = trial.CASES[row['case']][3]
            for (s, p), expected in zip(product(range(2), repeat=2),
                                        ['correct', 'person', 'version', 'both'], strict=True):
                value = values[row['stage'] ^ s][row['person'] ^ p]
                self.assertEqual(trial.classify(row, value), expected)
            self.assertEqual(trial.classify(row, None), 'unresolved')
            self.assertEqual(trial.classify(row, 0), 'other')

    def test_always_current_fails_every_time_pair(self):
        current = [trial.CASES[r['case']][3][1][r['person']] for r in self.rows]
        self.assertEqual(trial.scores(self.rows, current), dict(original={'version': 8}, revised={'correct': 8},
                                                               across_time=0, across_people=4, full=0))
        correct = [r['expected'] for r in self.rows]
        correct[0] = None
        result = trial.scores(self.rows, correct)
        self.assertEqual((result['across_time'], result['across_people'], result['full']), (7, 7, 3))
        with self.assertRaises(ValueError):
            trial.scores(self.rows, correct[:-1])

    def test_reject_substituted_history(self):
        with self.assertRaisesRegex(ValueError, 'Changed register'):
            list(trial.questions(0, self.histories[1]))
