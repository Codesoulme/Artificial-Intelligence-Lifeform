import unittest

from scripts import audit_spora_role_pairs as study

torch = study.torch


class RolePairTests(unittest.TestCase):
    def setUp(self):
        self.old = study.prior.study.cases()
        self.train, self.tests = study.capture.cases(self.old)

    def test_splits_and_paired_views(self):
        old = self.old + study.capture.previous.cases()
        questions = old + self.train + self.tests
        self.assertEqual(len({r['question'] for r in questions}), len(questions))
        self.assertEqual(len(self.train), 36)
        self.assertEqual(len(self.tests), 576)
        people = {r.get('person', r.get('name')) for r in old}
        items = {r['item'] for r in old if 'item' in r}
        items.update(scene[1] for scenes in study.prior.study.SCENES.values() for scene in scenes)
        for group in study.ORDERS:
            teaching = {r['question'] for r in old if r['group'] == group}
            self.assertEqual(sum(t['source'] in teaching for t in self.train), 18)
        for group in ('first', 'second'):
            batch = [r for r in self.tests if r['group'] == group]
            self.assertEqual(len(batch), 288)
            self.assertTrue(people.isdisjoint(r['person'] for r in batch))
            self.assertTrue(items.isdisjoint(r['item'] for r in batch))
            people.update(r['person'] for r in batch)
            items.update(r['item'] for r in batch)
            for i in range(0, 288, 4):
                rows = batch[i:i+4]
                self.assertEqual([r['view'] for r in rows], list(study.capture.VIEWS))
                self.assertEqual(len({tuple(c for c in r['question'] if c.isdigit()) for r in rows}), 1)
                self.assertEqual([r['question'].count('|') for r in rows], [0, 0, 9, 9])

    def test_contrast_metrics_distinguish_consistent_errors(self):
        batch = self.tests[:8]
        before = [r['label'] for r in batch]
        result = study.metrics(batch, [1]*4+[1, 1, 0, 1], before)
        self.assertEqual(result['consistent'], 1)
        self.assertEqual(result['robust'], 0)
        self.assertEqual(result['identifier_as_count'], 4)
        self.assertEqual(result['lost'], [0, 1, 2, 3, 6])
        self.assertEqual((result['layout'], result['wording']), (1, 1))
        batch[0] = dict(batch[0], person='other')
        with self.assertRaisesRegex(ValueError, 'equivalent'):
            study.metrics(batch, before, before)

    def test_arrival_order_invariance_and_removal_of_every_derived_view(self):
        x = torch.eye(10)
        families = {'a': dict(zip(('a', 'a1', 'a2', 'a3'), x[2:6], strict=True)),
                    'b': dict(zip(('b', 'b1', 'b2', 'b3'), x[6:], strict=True))}
        active = {'b': (1, ('review-b',)), 'a': (2, ('review-a',))}
        args = torch.zeros(10, 3), x[:2], families
        for mode in study.MODES:
            left = study.views.fit_views(*args, active, mode)
            right = study.views.fit_views(*args, dict(reversed(list(active.items()))), mode)
            self.assertEqual(study.prior.signature(left), study.prior.signature(right))
            partial = study.views.fit_views(*args, {'b': active['b']}, mode)
            self.assertTrue(set(partial.sources).isdisjoint(families['a']))
            self.assertEqual(len(partial.sources), 4 if mode == 'expanded' else 1)
            self.assertFalse(study.views.fit_views(*args, {}, mode).sources)
        families['a']['b'] = families['a'].pop('a3')
        with self.assertRaisesRegex(ValueError, 'Ambiguous'):
            study.views.fit_views(*args, active, 'expanded')

    def test_cannot_merge_unrelated_examples_or_add_an_extra_view(self):
        self.train[0]['source'], self.train[3]['source'] = self.train[3]['source'], self.train[0]['source']
        with self.assertRaisesRegex(ValueError, 'variant'):
            study.build_families(self.old, range(len(self.old)), self.train, range(len(self.train)))
