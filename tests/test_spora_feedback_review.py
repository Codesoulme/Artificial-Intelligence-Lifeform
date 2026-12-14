from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
import unittest
from unittest.mock import patch

from scripts import spora_feedback_review as review
from scripts.probe_spora_feedback_review import simulate
from spora.event_ledger import EventLedger, canonical
from spora.research_feedback_permission import fingerprint, supported
from tests import test_spora_explicit_feedback as explicit
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey


class ReviewTests(unittest.TestCase):
    def setUp(self):
        fixture = explicit.ExplicitFeedbackTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.fixture = fixture
        self.book = fixture.book
        self.ref, _ = self.book.submit(fixture.ref, 'correction', previous=None, text='first')
        self.pins = review.Heads(fixture.head, self.book.head, '')
        self.service = self.reopen()

    def reopen(self, key=None):
        return review.Review(self.fixture.store.path, self.fixture.tok, (key or self.fixture.owner).public_key())

    def issue(self, ref=None, action='allow'):
        card = self.service.prepare(self.pins, ref or self.ref, action)
        return simulate(self.service, self.pins, card, fingerprint(card), self.fixture.owner)

    def commit(self, envelope):
        pin, duplicate = self.service.accept(self.pins, envelope)
        self.assertFalse(duplicate)
        self.pins = replace(self.pins, decision=pin)
        return pin

    def note(self, scope='preference', previous=None, **kwargs):
        ref, _ = self.book.submit(self.fixture.ref, scope, previous=previous, text='first', **kwargs)
        self.pins = replace(self.pins, feedback=self.book.head)
        return ref

    def test_display_is_exact_and_has_no_reasoning(self):
        card = self.service.prepare(self.pins, self.ref, 'allow')
        self.assertEqual([card[k] for k in ('question', 'answer', 'text')], ['question', 'final', 'first'])
        self.assertNotIn('draft', canonical(card))
        for field in ('question', 'answer', 'text', 'outcome', 'feedback', 'trace'):
            with self.subTest(field=field), self.assertRaises(ValueError):
                altered = dict(card, **{field: 'different'})
                self.service.recheck(self.pins, altered, fingerprint(altered))
        for field in ('scope', 'previous', 'parent'):
            altered = deepcopy(card)
            altered['decision'][field] = 'different'
            with self.assertRaises(ValueError):
                self.service.recheck(self.pins, altered, fingerprint(altered))
        with self.assertRaises(ValueError):
            self.service.recheck(self.pins, card, 'wrong')
        self.assertFalse(self.service.path.exists())

    def test_prepared_and_signed_are_not_committed(self):
        card = self.service.prepare(self.pins, self.ref, 'allow')
        signed = self.issue()
        stale = self.pins
        self.assertEqual(self.reopen().active(self.pins), {})
        self.note()
        with self.assertRaises(ValueError):
            self.service.recheck(stale, card, fingerprint(card))
        for pins in (stale, self.pins):
            with self.assertRaises(ValueError):
                self.service.accept(pins, signed)
        with self.assertRaisesRegex(ValueError, 'Untrusted'):
            self.service.accept(self.pins, dict(signed, feedback=self.pins.feedback))
        self.assertFalse(self.service.path.exists())

    def test_wrong_key_scope_or_receipt_is_rejected(self):
        other = self.note()
        signed = self.issue()
        with self.assertRaises(ValueError):
            self.reopen(Ed25519PrivateKey.generate()).accept(self.pins, signed)
        for item in (dict(signed, ref=other), dict(signed, action='withdraw'), dict(signed, receipt={}),
                     dict(signed, extra='unexpected')):
            with self.assertRaises(ValueError):
                self.service.accept(self.pins, item)
        self.commit(signed)
        with self.assertRaises(ValueError):
            self.reopen(Ed25519PrivateKey.generate()).active(self.pins)

    def test_no_unsigned_metadata_or_alternative_signature_encoding(self):
        signed = self.issue()
        receipt = signed['receipt']
        for change in (dict(extra='not signed'), dict(signature=receipt['signature']+'=')):
            with self.assertRaises(ValueError):
                self.service.accept(self.pins, dict(signed, receipt=dict(receipt, **change)))
        self.assertFalse(self.service.path.exists())

    def test_ack_recovery_after_source_advanced_uses_exact_submitted_pin(self):
        signed = self.issue()
        self.service.accept(self.pins, signed)
        self.note('correction', previous=self.ref)
        with self.assertRaises(ValueError):
            self.reopen().accept(self.pins, signed)
        recovered = replace(self.pins, decision=fingerprint(signed))
        self.assertFalse(self.reopen().active(recovered))

    def test_simultaneous_decisions_have_one_successor(self):
        other = self.note()
        contenders = [self.issue(), self.issue(other)]

        def accept(envelope):
            try:
                return self.reopen().accept(self.pins, envelope)
            except ValueError as error:
                self.assertIn('Decision head mismatch', str(error))
                return None

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(accept, contenders))
        winner, = [r for r in results if r]
        self.assertEqual(len(self.reopen().active(replace(self.pins, decision=winner[0]))), 1)

    def test_lost_ack_and_later_retry(self):
        other = self.note()
        first, stale = self.issue(), self.pins
        append = EventLedger.append

        def interrupt(ledger, *args, **kwargs):
            append(ledger, *args, **kwargs)
            raise InterruptedError('lost acknowledgement')

        with patch.object(EventLedger, 'append', interrupt), self.assertRaises(InterruptedError):
            self.service.accept(stale, first)
        pin, duplicate = self.reopen().accept(stale, first)
        self.assertTrue(duplicate)
        self.pins = replace(stale, decision=pin)
        self.commit(self.issue(other))
        with self.assertRaises(ValueError):
            self.reopen().accept(stale, first)
        self.assertEqual(len(self.reopen().active(self.pins)), 2)

    def test_changed_runtime_invalidates_pending_and_suspends_committed(self):
        other = self.note()
        self.commit(self.issue())
        pending = self.issue(other)
        self.fixture.store.record_feedback(self.fixture.key, '不对')
        with self.assertRaises(ValueError):
            self.service.accept(self.pins, pending)
        trace, _, _ = review.load(self.fixture.store.path, self.fixture.tok)
        self.pins = replace(self.pins, trace=trace)
        self.assertFalse(self.service.active(self.pins))
        with self.assertRaises(ValueError):
            self.service.prepare(self.pins, other, 'allow')

    def test_correction_withdrawal_and_same_text_do_not_revive_old_dependency(self):
        old = self.commit(self.issue())
        newer = self.note('correction', previous=self.ref)
        self.assertFalse(self.service.active(self.pins))
        with self.assertRaises(ValueError):
            self.issue(newer)
        current = self.commit(self.issue(newer, 'replace'))
        active = self.reopen().active(self.pins)
        self.assertFalse(supported(active, [(old, self.ref, 'correction')]))
        self.assertTrue(supported(active, [(current, newer, 'correction')]))
        with self.assertRaises(ValueError):
            self.issue(self.ref, 'withdraw')
        self.commit(self.issue(newer, 'withdraw'))
        with self.assertRaises(ValueError):
            self.issue(newer)
        self.assertEqual(self.reopen().active(self.pins), {})

    def test_old_valid_database_and_wrong_head_are_rejected(self):
        other = self.note('outcome', outcome='mixed')
        self.commit(self.issue())
        prior = self.pins
        backup = self.service.path.with_suffix('.older')
        explicit.cli.audit.copy_ledger(self.service.path, backup)
        self.commit(self.issue(other))
        with self.assertRaises(ValueError):
            self.service.active(prior)
        backup.replace(self.service.path)
        with self.assertRaises(ValueError):
            self.reopen().active(self.pins)

    def test_withdrawn_note_can_only_release_prior_permission(self):
        self.commit(self.issue())
        self.book.submit(self.fixture.ref, 'correction', previous=self.ref, action='withdraw')
        self.pins = replace(self.pins, feedback=self.book.head)
        self.assertFalse(self.service.active(self.pins))
        self.commit(self.issue(action='withdraw'))
        with self.assertRaises(ValueError):
            self.issue()
