from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from scripts import audit_spora_feedback_learning as learn
from scripts import audit_spora_feedback_restart as restart
from spora.research_admission_learning import residual_bank, adapted_margin
from spora.research_revision_state import RevisionState


class FeedbackLearningTests(unittest.TestCase):
    def setUp(self):
        self.head = {'direction': torch.tensor([1., 0.]), 'midpoint': torch.zeros(2)}
        self.x = torch.tensor([-1., 0.])
        self.y = torch.tensor([0., 1.])

    def test_new_bank_is_optional_and_preserves_parent(self):
        saved = deepcopy(self.head)
        bank = residual_bank(self.head, [(self.x, 'change')], anchors=self.y[None])
        self.assertGreater(adapted_margin(self.head, self.x, bank), 0.)
        self.assertEqual(adapted_margin(self.head, self.x), -1.)
        self.assertEqual(adapted_margin(self.head, self.y, bank), 0.)
        for k in saved:
            self.assertTrue(torch.equal(self.head[k], saved[k]))

    def test_invalid_or_ambiguous_feedback_is_not_a_supervision_target(self):
        for samples in ([], [(self.x, 'uncertain')], [(torch.zeros(2), 'alias')],
                        [(self.y * float('nan'), 'change')]):
            with self.assertRaises(ValueError):
                residual_bank(self.head, samples)
        with self.assertRaises(ValueError):
            residual_bank(self.head, [(self.x, 'change')], anchors=torch.ones(1, 3))

    def test_feedback_must_be_bound_to_order_origin_and_label(self):
        samples = learn.source.partitions()
        features = {'feedback1': torch.eye(8)}
        ledger = RevisionState()
        for i, row in enumerate(samples['feedback1']):
            key = f'feedback1:{i}'
            ledger.append_ledger_event(learn.KIND, learn.receipt('feedback1', i, row), source='system',
                                       idempotency_key=key, event_id=key, confidence=0.)
        events = ledger.ledger_events
        result = learn.validated_examples(events, samples, features, 1)
        self.assertEqual([len(result[k]) for k in learn.FIELDS], [4, 4])
        changed = deepcopy(events)
        changed[0]['payload']['target'] = 'alias'
        for invalid in (changed, events[:-1], events[::-1], events + [events[0]],
                        [{**events[0], 'source': 'user_statement'}, *events[1:]]):
            with self.assertRaises(ValueError):
                learn.validated_examples(invalid, samples, features, 1)

    def test_two_restarts_and_out_of_order_rejection(self):
        for decision in ('change', 'alias', 'uncertain'):
            with TemporaryDirectory() as directory:
                root = Path(directory)
                trace = restart.parent.observe('occupation', 'a', 'b', decision)
                initial = restart.append(root, trace.ledger.ledger_events)
                first = restart.open_trace(root, [initial])
                restart.revert(first, 'occupation', decision)
                more = restart.append(root, first.ledger.ledger_events[3:])
                final = restart.open_trace(root, [initial, more])
                self.assertEqual(final.current(restart.NAME, 'occupation').value, 'a')
                self.assertNotIn('proposal', final.pending)
                with self.assertRaises(ValueError):
                    restart.open_trace(root, [more, initial])

    def test_new_regression_is_not_hidden_by_net_gain(self):
        rows = [('occupation', 'a', 'b', t) for t in ['change', 'alias', 'change']]
        def decisions(*items):
            return [{'decision': d} for d in items]
        metrics = learn.metrics(rows, decisions('alias', 'alias', 'alias'), decisions('change', 'change', 'change'))
        self.assertEqual((metrics['gained'], metrics['lost'], metrics['false_changes']), (2, 1, 1))
