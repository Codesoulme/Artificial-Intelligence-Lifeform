from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from scripts import audit_spora_ui_paired as audit


paired = audit.paired
single = audit.old.single
demo = single.demo


def example(relative, change, direct, *, masked=False):
    x = torch.tensor([[relative, change, direct], [relative, change, -direct]], dtype=torch.float32)
    y = x.clone()
    if masked:
        y[:, 2] = 0
    return torch.stack([x, y], dim=1).flatten()


class PairedTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / 'ledger.json'
        self.store = demo.open_state(self.path, single.VERSION)
        self.tool, self.owner = (demo.Ed25519PrivateKey.generate() for _ in range(2))
        self.learner = single.learner(self.tool.public_key(), self.owner.public_key())
        self.vectors = dict(a=example(1, -1, 0), b=example(1, 1, 0),
                            c=example(-1, 0, 1), d=example(-1, 0, -1))
        self.targets = dict(a=(0, 1), b=(1, 0), c=(0, 0), d=(1, 1))

    def add(self, count=8):
        for i in range(count):
            q, p = 'abcd'[i//2], i % 2
            single.record(self.store, self.learner, self.tool, self.owner, self.vectors, i,
                          (p, q, self.targets[q][p]))
        return self.store.state.ledger_events[-1]['event_id']

    def snapshot(self):
        return paired.PairedActions(self.learner, demo.open_state(self.path, single.VERSION), self.vectors)

    def test_role_and_literal_decisions_on_both_orders(self):
        self.add()
        model = self.snapshot()
        inputs = {q+'1': x for q, x in self.vectors.items()}
        expected = {q+'1': pair for q, pair in self.targets.items()}
        for hybrid in (False, True):
            self.assertEqual(audit.proposals(model, inputs, hybrid), expected)
        aliases = {'alias': example(-1, 0, -1, masked=True)}
        self.assertEqual(audit.proposals(model, aliases, True)['alias'], (1, 1))
        self.assertEqual(model.predict({'tie': example(-1, 0, 0)})['tie'], (None, None))
        with self.assertRaisesRegex(ValueError, 'override'):
            model.predict(self.vectors)

    def test_incomplete_supervision_abstains(self):
        self.add(7)
        model = self.snapshot()
        self.assertEqual(model.predict({'novel': self.vectors['a']}), {'novel': (None, None)})

    def test_withdrawal_prevents_stale_inference(self):
        ref = self.add()
        before = self.snapshot()
        self.learner.withdraw(self.store, ref, self.owner)
        inputs = {'new': self.vectors['b']}
        with self.assertRaisesRegex(ValueError, 'Stale'):
            before.predict(inputs)
        self.assertEqual(self.snapshot().predict(inputs)['new'], (None, None))
        with self.assertRaisesRegex(ValueError, 'Stale'):
            before.predict(inputs)

    def test_invalid_inputs_and_transformed_overlap(self):
        for bad in (torch.tensor([]), torch.ones(7), torch.ones(8, dtype=torch.long),
                    torch.full((8,), float('nan')), torch.ones(2, 4)):
            with self.assertRaises(ValueError):
                paired.split(bad)
        self.assertEqual(len(audit.fresh.prompts()), 40)
