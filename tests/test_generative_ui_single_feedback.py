from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from scripts import audit_spora_ui_single_feedback as experiment


demo = experiment.demo


class SingleFeedbackTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / 'ledger.json'
        self.store = demo.open_state(self.path, experiment.VERSION)
        self.tool = demo.Ed25519PrivateKey.generate()
        self.owner = demo.Ed25519PrivateKey.generate()
        self.model = self.reader()
        self.vectors = dict(zip(('stay', 'change', 'other'), torch.eye(3), strict=True))

    def reader(self):
        return experiment.learner(self.tool.public_key(), self.owner.public_key())

    def add(self, index, previous, text, target, approve=True):
        return experiment.record(self.store, self.model, self.tool, self.owner, self.vectors,
                                 index, (previous, text, target), approve=approve)

    def choose(self, previous, question):
        return self.model.choose(experiment.EFFECTS[previous], question, self.vectors[question])

    def test_unconfirmed_execution_and_one_source_do_not_generalize(self):
        self.add(1, 0, 'stay', 0, approve=False)
        self.model.refresh(self.store, self.vectors)
        self.assertIsNone(self.choose(0, 'stay'))
        self.add(2, 0, 'stay', 0)
        self.model.refresh(self.store, self.vectors)
        self.assertEqual(self.choose(0, 'stay'), 'minimum')
        self.assertIsNone(self.choose(1, 'stay'))
        self.assertIsNone(self.choose(0, 'other'))
        with self.assertRaisesRegex(ValueError, 'vector changed'):
            self.model.choose('minimum', 'stay', self.vectors['other'])
        self.add(3, 0, 'change', 1)
        self.model.refresh(self.store, self.vectors)
        self.assertEqual(self.choose(0, 'change'), 'maximum')
        self.assertEqual(len(self.model.banks['minimum'].sources), 2)

    def test_reviewer_cannot_be_executor_and_wrong_receipt_fails_closed(self):
        with self.assertRaisesRegex(ValueError, 'independent'):
            experiment.learner(self.tool.public_key(), self.tool.public_key())
        self.add(1, 0, 'stay', 0)
        wrong = experiment.learner(self.tool.public_key(), demo.Ed25519PrivateKey.generate().public_key())
        with self.assertRaisesRegex(ValueError, 'confirmation'):
            wrong.refresh(self.store, self.vectors)
        wrong = experiment.learner(demo.Ed25519PrivateKey.generate().public_key(), self.owner.public_key())
        with self.assertRaisesRegex(ValueError, 'receipt'):
            wrong.refresh(self.store, self.vectors)
        self.model.refresh(self.store, self.vectors)
        with self.assertRaisesRegex(ValueError, 'confirmation'):
            self.model.refresh(self.store, dict(self.vectors, stay=self.vectors['other']))
        with self.assertRaisesRegex(ValueError, 'Unverified'):
            self.choose(0, 'stay')
        with self.assertRaisesRegex(ValueError, 'Missing confirmed'):
            self.model.refresh(self.store, {})

    def test_conflict_withdrawal_and_independent_history(self):
        first, prior = self.add(0, 0, 'stay', 0)
        self.add(1, 1, 'stay', 1)
        reader = demo.open_state(self.path, experiment.VERSION)
        self.model.refresh(reader, self.vectors)
        unaffected = self.model.banks['maximum']
        contrary, _ = self.add(2, 0, 'stay', 1)
        with self.assertRaisesRegex(ValueError, 'Stale'):
            self.choose(0, 'stay')
        self.model.refresh(reader, self.vectors)
        self.assertIsNone(self.choose(0, 'stay'))
        self.assertEqual(self.choose(1, 'stay'), 'maximum')
        self.assertIs(self.model.banks['maximum'], unaffected)
        contrary[0].withdraw(contrary[1], self.tool)
        self.model.refresh(reader, self.vectors)
        self.assertEqual(self.choose(0, 'stay'), 'minimum')
        prior[0].withdraw(prior[1], self.tool)
        with self.assertRaisesRegex(ValueError, 'Stale'):
            self.choose(0, 'stay')
        self.model.refresh(reader, self.vectors)
        self.assertIsNone(self.choose(0, 'stay'))
        self.assertEqual(self.choose(1, 'stay'), 'maximum')
        self.assertIs(self.model.banks['maximum'], unaffected)
        self.assertIsNotNone(first[0].suggest(experiment.CATALOG, 'minimum'))

    def test_duplicate_support_and_archive(self):
        a, _ = self.add(0, 0, 'stay', 0)
        b, _ = self.add(1, 0, 'stay', 0)
        self.model.refresh(self.store, self.vectors)
        old = self.model.banks['minimum'].sources
        self.assertEqual(len(old), 1)
        a[0].withdraw(a[1], self.tool)
        with self.store._write_lock():
            self.store.state.compact_ledger(self.path.parent, max_active_events=3, keep_events=1)
            self.store._save()
        self.model = self.reader()
        self.model.refresh(demo.open_state(self.path, experiment.VERSION), self.vectors)
        self.assertEqual(self.choose(0, 'stay'), 'minimum')
        self.assertNotEqual(self.model.banks['minimum'].sources, old)
        b[0].withdraw(b[1], self.tool)
        self.model.refresh(self.store, self.vectors)
        self.assertFalse(self.model.banks)

    def test_reviewer_can_withdraw_without_denying_execution(self):
        live, _ = self.add(0, 0, 'stay', 0)
        ref = self.store.state.ledger_events[-1]['event_id']
        self.model.refresh(self.store, self.vectors)
        with self.assertRaisesRegex(ValueError, 'Unauthorized'):
            self.model.withdraw(self.store, ref, self.tool)
        with self.assertRaisesRegex(ValueError, 'Unknown'):
            self.model.withdraw(self.store, 'absent', self.owner)
        event = self.model.withdraw(self.store, ref, self.owner)
        self.assertEqual(event, self.model.withdraw(self.store, ref, self.owner))
        self.assertEqual(live[0].suggest(experiment.CATALOG, 'minimum'), 'minimum')
        with self.assertRaisesRegex(ValueError, 'Stale'):
            self.choose(0, 'stay')
        self.model.refresh(demo.open_state(self.path, experiment.VERSION), {})
        self.assertFalse(self.model.banks)

    def test_ledger_digest_alone_does_not_authorize_unconfirmation(self):
        self.add(0, 0, 'stay', 0)
        with self.store._write_lock():
            event = self.store.state.ledger_events[-1]
            target = self.model._target(self.store, event)
            self.store.state.append_ledger_event(
                'ui.confirmation_withdrawn', dict(target=target, signature=event['payload']['confirmation']),
                source='user_undo', idempotency_key='unconfirmed')
            self.store._save()
        with self.assertRaisesRegex(ValueError, 'Invalid confirmation withdrawal'):
            self.model.refresh(self.store, self.vectors)

    def test_min_max_queries_exclude_ambiguous_sources(self):
        for arg in (True, 2, -1):
            with self.assertRaises(ValueError):
                experiment.execute(arg, [1, 2])
        with self.assertRaises(ValueError):
            experiment.execute(1, [3, 3])
        self.assertEqual(experiment.execute(1, [-4, 0, 3, 3]), 3)
        self.assertEqual(experiment.execute(0, [-4, 0, 3, 3]), -4)
