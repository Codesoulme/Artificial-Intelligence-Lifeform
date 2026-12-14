from collections import Counter
from copy import deepcopy
import unittest

from scripts import audit_spora_number_roles as study


class NumberRoleTests(unittest.TestCase):
    def setUp(self):
        self.rows = study.cases()
        self.events = study.simulate(self.rows)

    def test_matched_triples_and_unseen_examples(self):
        self.assertEqual(Counter(r['group'] for r in self.rows),
                         dict(anchor=12,alpha=6,beta=6,first=72,second=72))
        self.assertEqual(sum(r['native'] for r in self.rows),24)
        prior = self.rows[:24]
        for i in range(0,len(self.rows),3):
            trio = self.rows[i:i+3]
            self.assertEqual([r['label'] for r in trio],[0,1,2])
            self.assertEqual(len({tuple(c for c in r['question'] if c.isdigit()) for r in trio}),1)
            for r in trio:
                if i>=24:
                    self.assertNotIn(r['name'],{s['name'] for s in prior})
                    self.assertNotIn(r['pair'],{s['pair'] for s in prior})

    def test_only_confirmed_synthetic_examples_are_available(self):
        states = study.replay(self.rows,self.events)
        self.assertEqual([len(s) for s in states],[0,6,12,6,0])
        self.assertEqual(set(states[2]),{r['question'] for r in self.rows if r['group'] in ('alpha','beta')})
        self.assertEqual(set(states[3]),set(states[2])-set(states[1]))
        self.assertEqual(states[0],states[-1])

    def test_truncation_tamper_and_foreign_valid_ledger(self):
        changed = deepcopy(self.events)
        changed[0]['payload']['label'] = 1
        other = deepcopy(self.rows)
        other[12]['question'] = other[-1]['question']
        for events in (changed,self.events[:-1],study.simulate(other)):
            with self.assertRaises(ValueError):
                study.replay(self.rows,events)

    def test_partial_and_complete_rollback(self):
        vectors = study.torch.eye(len(self.rows))
        results, weights = study.evaluate(self.rows,vectors,self.events)
        self.assertEqual(results[0],results[4])
        self.assertEqual(results[2]['scores']['beta']['local']['correct'],6)
        self.assertEqual(results[3]['scores']['alpha'],results[0]['scores']['alpha'])
        self.assertEqual(weights['3.keys'].shape[0],6)
        vectors[0].zero_()
        with self.assertRaises(ValueError):
            study.evaluate(self.rows,vectors,self.events)

    def test_equal_total_can_hide_a_new_false_count(self):
        preds = [dict(parent=a,local=b) for a,b in [(0,1),(0,1),(2,2)]]
        score = study.score(self.rows[:3],preds,'local')
        self.assertEqual((score['correct'],score['gained'],score['lost']),(2,1,1))
        self.assertEqual((score['identifier_as_count'],score['unknown_as_count'],score['triples']),(1,0,0))
