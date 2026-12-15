from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from scripts import audit_spora_ui_single_feedback as study
from spora.research_ui_scope import ScopedActions, ScopeReadout, fit_routers


class ScopeTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / 'ledger.json'
        self.store = study.demo.open_state(self.path, study.VERSION)
        self.tool = study.demo.Ed25519PrivateKey.generate()
        self.owner = study.demo.Ed25519PrivateKey.generate()
        self.model = study.learner(self.tool.public_key(), self.owner.public_key())
        self.vectors = dict(zip('abcd', torch.eye(4), strict=True))
        self.rows = [(q, p, target) for p in (0, 1)
                     for q, target in zip('abcd', (p, 1-p, 0, 1), strict=True)]
        self.routers = fit_routers(self.rows, self.vectors)

    def add(self, n, previous, question, target):
        study.record(self.store, self.model, self.tool, self.owner, self.vectors,
                     n, (previous, question, target))
        return self.store.state.ledger_events[-1]['event_id']

    def snapshot(self):
        reader = study.demo.open_state(self.path, study.VERSION)
        return ScopedActions(self.model, reader, self.vectors, self.routers)

    def test_router_uses_only_observed_choices(self):
        dependency, switch = self.routers
        self.assertEqual([dependency.sign(x) for x in self.vectors.values()], [1, 1, -1, -1])
        self.assertEqual([switch.sign(self.vectors[q]) for q in 'ab'], [-1, 1])
        inverted = [(q, p, 1-y) for q, p, y in reversed(self.rows)]
        same, opposite = fit_routers(inverted, self.vectors)
        self.assertEqual([same.sign(x) for x in self.vectors.values()], [1, 1, -1, -1])
        self.assertEqual([opposite.sign(self.vectors[q]) for q in 'ab'], [1, -1])

    def test_missing_repeated_or_invalid_evidence(self):
        for rows in (self.rows[:-1], self.rows + self.rows[:1], [], self.rows + [('x', True, 1)],
                     [row for row in self.rows if row[0] != 'a']):
            with self.assertRaises(ValueError):
                fit_routers(rows, self.vectors)
        for bad in (float('nan'), float('inf')):
            invalid = torch.full((4,), bad)
            with self.assertRaises(ValueError):
                fit_routers(self.rows, dict(self.vectors, a=invalid))
            with self.assertRaises(ValueError):
                self.routers[0].sign(invalid)
        with self.assertRaises(ValueError):
            ScopeReadout.fit(torch.empty(2, 0), [-1, 1])

    def test_no_evidence_or_one_sided_support_cannot_use_shared_readout(self):
        self.add(0, 0, 'c', 0)
        self.add(1, 0, 'd', 1)
        for n in (0, 1):
            if n:
                self.add(2, 1, 'c', 0)
            snapshot = self.snapshot()
            self.assertIsNotNone(snapshot.shared['routed'])
            for method in ('pooled', 'routed', 'transfer'):
                self.assertIsNone(snapshot.choose('maximum', 'new', self.vectors['d'], method))

    def test_known_actions_conflict_and_transfer(self):
        for i, (q, p, target) in enumerate(self.rows):
            self.add(i, p, q, target)
        model = self.snapshot()
        for q, p, target in self.rows:
            previous = study.EFFECTS[p]
            for text in (q, 'new'):
                self.assertEqual(model.choose(previous, text, self.vectors[q], 'transfer'),
                                 study.EFFECTS[target])
        self.add(8, 0, 'c', 1)
        model = self.snapshot()
        for method in ('pooled', 'routed', 'transfer'):
            self.assertIsNone(model.choose('minimum', 'c', self.vectors['c'], method))
            self.assertEqual(model.choose('maximum', 'c', self.vectors['c'], method), 'minimum')
        self.assertIsNone(model.shared['routed'])

    def test_magnitude_is_part_of_the_confirmation(self):
        self.add(0, 0, 'c', 0)
        self.add(1, 0, 'd', 1)
        self.snapshot()
        self.vectors['c'] *= 2
        with self.assertRaisesRegex(ValueError, 'confirmation'):
            self.snapshot()

    def test_withdrawal_invalidates_old_snapshot_even_after_refresh(self):
        ref = self.add(0, 0, 'c', 0)
        self.add(1, 0, 'd', 1)
        old = self.snapshot()
        self.assertEqual(old.choose('minimum', 'new', self.vectors['c']), 'minimum')
        self.model.withdraw(self.store, ref, self.owner)
        with self.assertRaisesRegex(ValueError, 'Stale'):
            old.choose('minimum', 'new', self.vectors['c'])
        new = self.snapshot()
        self.assertIsNone(new.choose('minimum', 'new', self.vectors['c']))
        with self.assertRaisesRegex(ValueError, 'Stale'):
            old.choose('minimum', 'new', self.vectors['c'])
