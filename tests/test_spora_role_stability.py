from dataclasses import replace
import unittest

from scripts import audit_spora_role_stability as study
from spora.research_role_stability import POLICIES, RoleSelection, Trial, choose
from tests.test_spora_grounded_roles import example, submit

torch = study.torch


class StabilityTests(unittest.TestCase):
    def test_selection_cannot_trade_an_old_correct_probe_for_two_gains(self):
        parent = Trial((), 0., frozenset({1, 2}), None)
        full = replace(parent, scale=1., correct=frozenset({2, 3, 4, 5}))
        half = replace(parent, scale=.5, correct=frozenset({1, 2, 4}))
        quarter = replace(half, scale=.25)
        trials = [full, half, quarter]
        self.assertIs(choose('direct', parent, trials), full)
        self.assertIs(choose('total', parent, trials), full)
        self.assertIs(choose('protect', parent, trials), parent)
        self.assertIs(choose('scaled', parent, trials), half)
        self.assertIs(choose('scaled', half, trials), half)
        with self.assertRaises(ValueError):
            choose('unknown', parent, trials)

    def test_selection_tracks_previous_improvements_not_only_frozen_parent(self):
        last = Trial((), 1., frozenset({1, 2, 3}), None)
        changed = replace(last, correct=frozenset({1, 2, 4, 5}))
        self.assertIs(choose('protect', last, [changed]), last)
        self.assertIs(choose('scaled', last, [changed]), last)

    def test_case_groups_and_roles_are_disjoint_and_balanced(self):
        rows = study.capture.cases()
        old = study.prior.study.cases()
        self.assertEqual(len(set(r['question'] for r in rows+old)), len(rows)+len(old))
        people = {r['name'] for r in old}
        items = {s[1] for group in study.prior.study.SCENES.values() for s in group}
        for group in ('guard', 'first', 'second'):
            batch = [r for r in rows if r['group'] == group]
            self.assertEqual(len(batch), 144)
            self.assertTrue(people.isdisjoint(r['person'] for r in batch))
            self.assertTrue(items.isdisjoint(r['item'] for r in batch))
            people.update(r['person'] for r in batch)
            items.update(r['item'] for r in batch)
            for i in range(0, 144, 3):
                trio = batch[i:i+3]
                self.assertEqual([r['label'] for r in trio], [0, 1, 2])
                self.assertEqual(len({tuple(c for c in r['question'] if c.isdigit()) for r in trio}), 1)

    def test_no_rewind_or_skipping_and_invalidation_beats_protection(self):
        book, grant = example()
        x = torch.eye(4)
        args = torch.zeros(4, 3), x[:2], {'q': x[2]}, [grant]
        with self.assertRaises(ValueError):
            RoleSelection(*args, [])
        selector = RoleSelection(*args, [(x[2], 1)])
        with self.assertRaisesRegex(ValueError, 'consecutive'):
            selector.advance(book, through_hash=grant.review_hash)
        for row in book.ledger.ledger_events:
            self.assertFalse(selector.advance(book, through_hash=row['event_hash']))
        for policy in POLICIES:
            self.assertEqual(selector.selected[policy].correct, {0})
        pin = submit(book, 'withdraw', 'withdraw', target='0')
        self.assertTrue(selector.advance(book, through_hash=pin))
        for policy in POLICIES:
            self.assertIs(selector.selected[policy], selector.parent)
        with self.assertRaisesRegex(ValueError, 'consecutive'):
            selector.advance(book, through_hash=grant.review_hash)

    def test_shrinking_keeps_the_unscaled_candidate_unchanged(self):
        book, grant = example()
        x = torch.eye(4)
        parent = torch.zeros(4, 3)
        parent[2, 0] = .8
        selector = RoleSelection(parent, x[:2], {'q': x[2]}, [grant], [(x[2], 0)])
        for row in book.ledger.ledger_events:
            selector.advance(book, through_hash=row['event_hash'])
        trial = selector.selected['direct']
        self.assertIs(selector.selected['scaled'], selector.parent)
        small = selector._trial(trial.reader, trial.support, .125)
        self.assertEqual(small.reader.read(x[2])['local'], 0)
        self.assertEqual(trial.reader.read(x[2])['local'], 1)
        pin = submit(book, 'revoke', 'revoke', target='review')
        self.assertTrue(selector.advance(book, through_hash=pin))

    def test_equal_score_can_conceal_a_negative_flip(self):
        class Stub:
            def __init__(self, answers):
                self.answers = answers

            def read(self, i):
                return {'local': self.answers[i]}

        def entry(ids):
            return dict(decisions={p: dict(ids=ids, scale=float(bool(ids))) for p in POLICIES})

        readers = {((), 0.): Stub([1, 1]), ((1,), 1.): Stub([0, 0])}
        stages = study.measure([entry([]), entry([1]), entry([])], readers, [0, 1], [1, 0])['direct']
        self.assertEqual([s['correct'] for s in stages], [1, 1, 1])
        self.assertEqual(stages[1]['lost'], [0])
        self.assertEqual(stages[2]['dropped'], [1])
        self.assertEqual(stages[2]['lost'], [])
