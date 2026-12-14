import unittest

from spora.research_scoped_alias import ScopedAliasTrace
from spora.research_revision_ledger import make_ledger_event


class ScopedAliasTests(unittest.TestCase):
    key = 'p', 'occupation'

    def setUp(self):
        self.trace = ScopedAliasTrace()
        self.send('base', 'observe', value='old')
        self.send('report', 'observe', 'base', 'document', value='second', signal='alias')

    def send(self, event, action, reference=None, source='user_statement', **options):
        return self.trace.submit(event, *self.key, source=source, action=action, reference=reference, **options)

    def link(self):
        self.assertEqual(self.send('alias', 'confirm_alias', 'report', 'user_confirmation'), 'linked')

    def test_scope_and_source(self):
        self.assertIsNone(self.trace.evidence(*self.key, 'second'))
        for source in ('model_inference', 'document', 'user_statement'):
            self.assertEqual(self.send(source, 'confirm_alias', 'report', source), 'unmatched')
        for key in (('q', 'occupation'), ('p', 'residence')):
            self.assertEqual(self.trace.submit(str(key), *key, action='confirm_alias',
                             source='user_confirmation', reference='report'), 'unmatched')
        self.link()
        self.assertEqual(self.send('repeat', 'observe', 'base', value='second', signal='change'), 'known_alias')
        self.assertEqual(self.trace.evidence(*self.key, 'second'), 'alias')
        self.assertIsNone(self.trace.evidence(*self.key, 'similar'))
        self.assertFalse(self.trace.pending)
        self.assertEqual(len(self.trace.history[self.key]), 1)

    def test_explicit_correction_after_confirmation(self):
        self.link()
        self.assertEqual(self.send('conflict', 'correct', 'base', value='second', signal='change'), 'pending')
        self.assertEqual(self.send('change', 'confirm', 'conflict', 'user_confirmation'), 'confirmed')
        self.assertEqual(self.trace.current(*self.key).value, 'second')
        self.assertFalse(self.trace.aliases)

    def test_undo_does_not_revive_or_rebind(self):
        self.link()
        self.send('wait', 'observe', 'base', value='maybe')
        self.send('new', 'correct', 'base', value='new', signal='change')
        self.send('back', 'undo', 'new', 'user_undo')
        self.trace = ScopedAliasTrace.replay(self.trace.ledger.ledger_events)
        self.assertEqual(self.trace.current(*self.key).value, 'old')
        self.assertIsNone(self.trace.evidence(*self.key, 'second'))
        self.assertEqual(self.send('late', 'confirm_alias', 'wait', 'user_confirmation'), 'expired')
        self.assertEqual(self.send('old', 'observe', 'base', value='second'), 'stale')

    def test_revoke_idempotent_and_stale_receipts(self):
        self.send('also', 'observe', 'base', value='second')
        self.link()
        self.assertEqual(self.send('late', 'confirm', 'also', 'user_confirmation'), 'unmatched')
        self.send('c', 'correct', 'base', value='second')
        self.assertEqual(self.send('same', 'confirm_alias', 'c', 'user_confirmation'), 'already_linked')
        self.send('queued', 'correct', 'base', value='second')
        self.assertEqual(self.send('bad', 'revoke_alias', 'alias', 'document'), 'unmatched')
        self.assertEqual(self.trace.submit('other', 'q', 'occupation', action='revoke_alias',
                         source='user_undo', reference='alias'), 'unmatched')
        self.assertEqual(self.send('undo', 'revoke_alias', 'alias', 'user_undo'), 'revoked')
        self.trace = ScopedAliasTrace.replay(self.trace.ledger.ledger_events)
        n = self.trace.ledger.ledger_event_count
        self.link()
        self.assertEqual(self.trace.ledger.ledger_event_count, n)
        self.assertIsNone(self.trace.evidence(*self.key, 'second'))
        self.assertEqual(self.send('late2', 'confirm_alias', 'queued', 'user_confirmation'), 'unmatched')
        self.assertEqual(self.send('again', 'observe', 'base', value='second'), 'pending')
        self.send('linked2', 'confirm_alias', 'again', 'user_confirmation')
        self.assertEqual(self.send('undo2', 'revoke_alias', 'alias', 'user_undo'), 'unmatched')
        self.assertEqual(self.trace.evidence(*self.key, 'second'), 'linked2')

    def test_no_substitution_or_rehashed_bad_result(self):
        with self.assertRaises(ValueError):
            self.send('bad', 'confirm_alias', 'report', 'user_confirmation', value='other')
        self.link()
        events = self.trace.ledger.ledger_events
        last = events[-1]
        forged = make_ledger_event(last['kind'], dict(last['payload'], status='confirmed'),
            source='system', idempotency_key='alias', confidence=0., event_id='alias',
            parent_event_id='report', parent_hash=events[-2]['event_hash'], state_version=2)
        with self.assertRaisesRegex(ValueError, 'disagrees'):
            ScopedAliasTrace.replay(events[:-1] + [forged])

    def test_without_initial_binding_or_withdrawn(self):
        t = ScopedAliasTrace()
        t.submit('doc', *self.key, source='document', action='observe', value='second')
        self.assertEqual(t.submit('review', *self.key, source='user_confirmation', action='confirm_alias',
                                  reference='doc'), 'expired')
        self.send('cancel', 'withdraw', 'report', 'user_undo')
        self.assertEqual(self.send('again', 'confirm_alias', 'report', 'user_confirmation'), 'unmatched')
