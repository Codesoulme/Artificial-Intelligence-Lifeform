import copy
import unittest

import torch

from scripts import audit_spora_admission_probe as probe
from scripts import audit_spora_admission_signal as signal
from spora.research_relation_admission import AdmissionTrace
from spora.research_revision_ledger import make_ledger_event


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        self.trace = AdmissionTrace()
        self.key = ('one', 'residence')
        self.initial = dict(source='user_statement', action='observe', value='old')
        self.trace.submit('start', *self.key, **self.initial)

    def pending(self):
        return self.trace.submit('report', *self.key, source='document', action='correct', value='report',
                                 signal='change', reference='start')

    def test_stale_even_after_undo(self):
        self.assertEqual(self.pending(), 'pending')
        self.trace.submit('new', *self.key, source='user_statement', action='correct', signal='change',
                          reference='start', value='new')
        self.trace.submit('undo', *self.key, source='user_undo', action='undo', reference='new')
        trace = AdmissionTrace.replay(self.trace.ledger.ledger_events)
        self.assertEqual(trace.submit('late', *self.key, source='user_confirmation', action='confirm',
                                      reference='report'), 'expired')
        self.assertEqual(trace.current(*self.key).value, 'old')
        self.assertFalse(trace.pending)
        self.assertEqual(trace.ledger.verify_event_ledger()['events'], 5)

    def test_other_relation_does_not_expire_proposal(self):
        self.pending()
        self.trace.submit('other', 'one', 'occupation', **self.initial)
        self.assertEqual(self.trace.submit('wrong', 'one', 'occupation', source='user_confirmation',
                                           action='confirm', reference='report'), 'unmatched')
        self.assertEqual(self.trace.submit('ok', *self.key, source='user_confirmation',
                                           action='confirm', reference='report'), 'confirmed')
        self.assertEqual(self.trace.current(*self.key).value, 'report')
        self.assertEqual(self.trace.current('one', 'occupation').value, 'old')

    def test_withdrawal_never_confirms(self):
        self.pending()
        self.trace.submit('cancel', *self.key, source='user_undo', action='withdraw', reference='report')
        self.assertEqual(self.trace.submit('later', *self.key, source='user_confirmation', action='confirm',
                                           reference='report'), 'unmatched')
        self.assertEqual(len(self.trace.history[self.key]), 1)

    def test_bind_origin_intent_and_signal(self):
        for i, (source, action, decision) in enumerate([
                ('model_inference', 'correct', 'change'), ('unknown', 'correct', 'change'),
                ('user_statement', 'observe', 'change'), ('user_statement', 'correct', 'alias'),
                ('user_statement', 'correct', 'uncertain'), ('user_statement', 'correct', None)]):
            self.assertEqual(self.trace.submit(str(i), *self.key, source=source, action=action, value='new',
                                               reference='start', signal=decision), 'pending')
        self.assertEqual(self.trace.current(*self.key).value, 'old')
        self.assertEqual(len(self.trace.pending), 6)

    def test_idempotency_and_payload_conflict(self):
        self.assertEqual(self.trace.submit('start', *self.key, **self.initial), 'initial')
        with self.assertRaises(ValueError):
            self.trace.submit('start', *self.key, **{**self.initial, 'value': 'new'})
        self.assertEqual(self.trace.ledger.ledger_event_count, 1)

    def test_tampered_and_rehashed_bad_decisions_rejected(self):
        bad = copy.deepcopy(self.trace.ledger.ledger_events[0])
        bad['payload']['effective'] = 'other'
        with self.assertRaises(ValueError):
            AdmissionTrace.replay([bad])
        rebuilt = make_ledger_event(bad['kind'], bad['payload'], source='system', idempotency_key='start',
                                    parent_event_id=None, parent_hash='', state_version=0, confidence=0., event_id='start')
        with self.assertRaisesRegex(ValueError, 'disagrees'):
            AdmissionTrace.replay([rebuilt])

    def test_margin_and_partition(self):
        self.assertEqual(signal.verdict([2, -1, 2, -1]), 'change')
        self.assertEqual(signal.verdict([2, -1, 1, -2]), 'uncertain')
        with self.assertRaises(ValueError):
            signal.verdict([1, 2, 3, float('nan')])
        train, test = probe.partitions()
        self.assertEqual((len(train), len(test)), (24, 24))
        x, y = torch.eye(2)
        head = probe.fit([('change', x), ('change', x), ('alias', y)])
        self.assertGreater(probe.margin(head, x), 0)
        self.assertLess(probe.margin(head, y), 0)
