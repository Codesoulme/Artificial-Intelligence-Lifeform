from copy import deepcopy
import unittest

from scripts import train_spora_confirmation as trial
from scripts import audit_spora_confirmation_training as review


class TinyTokenizer:
    eos_token_id = 0

    def __len__(self):
        return 65536

    def encode(self, text, **kwargs):
        return list(map(ord, text))

    def decode(self, tokens, **kwargs):
        return ''.join(map(chr, tokens))


class ConfirmationTraining(unittest.TestCase):
    def test_disjoint_entities_and_balanced_edits(self):
        seen = set()
        for split, (pairs, jobs) in trial.SPLITS.items():
            words = {n for pair in pairs for n in pair} | set(jobs)
            self.assertTrue(seen.isdisjoint(words))
            seen.update(words)
            groups = list(trial.triples(split))
            self.assertEqual(len(groups), 32 if split == 'train' else 16)
            self.assertEqual(len({q for g in groups for q, _ in g}), len(groups)*3)
            for group in groups:
                a, b, empty = [y for _, y in group]
                self.assertIn((a, b), pairs)
                self.assertEqual(empty, trial.EMPTY)
                self.assertEqual(len({q.replace('负责人为'+y, '负责人为?') for q,y in group}), 1)

    def test_unstable_prefix_rejected(self):
        tok = TinyTokenizer()
        self.assertEqual(trial.suffix(tok, '答', '乙'), [[ord('答')], tok.encode('乙。')])
        tok.encode = lambda text, **kwargs: [len(text)]
        with self.assertRaises(ValueError):
            trial.suffix(tok, '答', '乙')

    def test_content_and_interventions(self):
        rows = [row for group in trial.triples('far') for row in group]
        names, previous, job, target = review.evidence(rows[0][0])
        self.assertEqual(previous, target)
        self.assertEqual(review.meaning(f'目前核实的{job}负责人是{target}。',job,names), target)
        self.assertEqual(review.meaning('目前尚未核实。',job,names), trial.EMPTY)
        self.assertEqual(review.meaning('和'.join(names),job,names), 'both')
        for value in ('李明', '不是'+target, '目前核实的别处负责人是'+target):
            with self.assertRaises(ValueError):
                review.meaning(value,job,names)
        good = [y for _,y in rows]
        biased = [review.evidence(q)[0][0] if y == trial.EMPTY else y for q,y in rows]
        stats, _, lost, paired = review.audit(rows, good, biased)
        self.assertEqual(stats['base','triples'], 16)
        self.assertEqual(len(lost),16)
        self.assertEqual(paired['base']['all_correct'],4)
        self.assertEqual(paired['candidate']['unknown','order','different'],8)
        self.assertEqual(paired['candidate']['unknown','record','different'],0)
        with self.assertRaises(ValueError):
            review.audit(rows[:-1], good[:-1], biased[:-1])

    def test_gates(self):
        tok = TinyTokenizer()
        splits = ('near', 'far', 'old')
        groups = {s: [['', y] for y in ('甲', '乙', trial.EMPTY)] for s in splits}
        groups['general'] = [['', '八']]
        before = {s: [tok.encode(y+'。') for y in ('甲','乙','乙')] for s in splits}
        before['general'] = [tok.encode('八。')]
        after = deepcopy(before)
        for s in ('near', 'far'):
            after[s][2] = tok.encode('未确认。')

        def passed(rows):
            return trial.grade(tok, {'groups':groups}, before, rows)['passed']

        self.assertTrue(passed(after))
        for split, index, text in [('near',2,'乙。'), ('far',2,'乙。'), ('old',0,'乙。'),
                                   ('old',2,'乙'*trial.base.LIMIT), ('general',0,'八\x00')]:
            changed = deepcopy(after)
            changed[split][index] = tok.encode(text)
            with self.subTest(split=split, text=text):
                self.assertFalse(passed(changed))
        after['old'].pop()
        with self.assertRaises(ValueError):
            passed(after)
