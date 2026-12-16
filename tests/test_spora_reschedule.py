from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from multiprocessing import get_context
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from scripts import spora_feedback_review as review
from scripts import spora_reschedule as flow
from scripts.probe_spora_feedback_review import simulate
from spora.event_ledger import digest
from spora.generation_trace import GenerationTrace, witness_value
from spora.research_ui_delivery import observe, reconcile_delivery
from spora.value_experience import ValueExperienceStore
from tests.test_spora_reviewed_reminders import ScheduleTokens


A = flow.Appointment('陶艺课', 575, 650)
B = flow.Appointment('声乐课', 850, 925)


def cold(path, journal, public, heads, receipt):
    service = review.Review(journal, ScheduleTokens(), Ed25519PublicKey.from_public_bytes(public))
    return (flow.read(flow.snapshot(path, receipt), A),
            flow.read(flow.snapshot(path, flow.capture(path)), A),
            flow.candidate(path, A, service, heads))


class RescheduleTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)/'ui.json'
        self.a = flow.request(self.path, A)
        self.b = flow.request(self.path, B)
        self.first = flow.capture(self.path)

    def preference(self):
        journal = self.path.with_name('preference.jsonl')
        path = journal.with_suffix('.generation.sqlite3')
        tok = ScheduleTokens()
        prompt = tok.encode('lead') + tok.encode('</think>')
        route = flow.reminders.ROUTE
        context = dict(route=route, synthetic=True, record_experience=True,
                       question_sha256=digest(b'lead'), facts=[])
        trace = GenerationTrace(path, tok, prompt, native=False, count=1, streamed=False, context=context)
        trace.finish([prompt + tok.encode('final') + [tok.eos_token_id]])
        turn = trace.commit(0)['event_hash']
        store = ValueExperienceStore(journal, before_append=lambda e: witness_value(path, journal, e))
        store.record_experience('lead', 'final', provenance_route=route, provenance_facts=[],
                                generation_event_hash=turn)
        self.key = Ed25519PrivateKey.generate()
        self.service = review.Review(journal, tok, self.key.public_key())
        head, book, _ = review.load(journal, tok)
        self.ref, _ = book.submit(turn, 'preference', previous=None, text='20')
        self.heads = review.Heads(head, book.head, '')

    def decide(self, action):
        card = self.service.prepare(self.heads, self.ref, action)
        envelope = simulate(self.service, self.heads, card, flow.fingerprint(card), self.key)
        pin, duplicate = self.service.accept(self.heads, envelope)
        self.assertFalse(duplicate)
        self.heads = replace(self.heads, decision=pin)

    def restore(self, appointment):
        return flow.GenerativeUISession.restore(flow.store(self.path), appointment.root)

    def test_late_receipt_then_withdrawal_and_cold_replay(self):
        self.preference()
        self.assertIsNone(flow.candidate(self.path, A, self.service, self.heads).minute)
        self.decide('allow')
        allowed = self.heads
        original = flow.read(flow.snapshot(self.path, self.first), A)
        self.assertEqual((original.action, original.applied, original.start.minute), (self.a, None, 575))
        before = flow.candidate(self.path, A, self.service, allowed)
        self.assertEqual(before.minute, 555)
        self.assertEqual(before.dependencies[-1], (allowed.decision, self.ref, 'preference'))
        handle = flow.reminders.handle(before)
        observe(self.restore(B), self.b, 'applied', state_code='minute-925')
        middle = flow.snapshot(self.path, flow.capture(self.path))
        self.assertEqual(flow.read(middle, B).start.minute, 925)
        self.assertEqual(flow.read(middle, A), original)
        self.assertEqual(flow.candidate(self.path, A, self.service, allowed, expected=handle), before)
        # The same request number in a different session cannot settle A.
        with self.assertRaises(ValueError):
            reconcile_delivery(self.restore(A), lambda _: (self.b, 'applied', 'minute-925'))
        self.assertIsNone(reconcile_delivery(self.restore(A), lambda _: None)['outcome'])
        context = reconcile_delivery(self.restore(A), lambda k: (k, 'applied', 'minute-650'))
        self.assertEqual(reconcile_delivery(self.restore(A), self.fail), context)
        final = flow.capture(self.path)
        updated = flow.read(flow.snapshot(self.path, final), A)
        self.assertEqual((updated.action, updated.applied, updated.start.minute), (self.a, True, 650))
        self.assertEqual(updated.outcome, context['outcome_event_id'])
        self.assertEqual(flow.read(flow.snapshot(self.path, self.first), A), original)
        with self.assertRaisesRegex(ValueError, 'Stale'):
            flow.candidate(self.path, A, self.service, allowed, expected=handle)
        current = flow.candidate(self.path, A, self.service, allowed)
        self.assertEqual(current.minute, 630)
        self.assertIn((updated.outcome, self.a, 'outcome'), current.dependencies)
        public = self.key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
        for withdraw in (False, True):
            if withdraw:
                self.decide('withdraw')
                with self.assertRaises(ValueError):
                    flow.candidate(self.path, A, self.service, allowed)
                with self.assertRaisesRegex(ValueError, 'Stale'):
                    flow.candidate(self.path, A, self.service, self.heads, expected=flow.reminders.handle(current))
            with ProcessPoolExecutor(max_workers=1, mp_context=get_context('spawn')) as pool:
                past, now, candidate = pool.submit(cold, self.path, self.service.journal, public,
                                                   self.heads, self.first).result(timeout=60)
            self.assertEqual((past, now), (original, updated))
            self.assertEqual(candidate.minute, None if withdraw else 630)
            self.assertEqual(candidate.dependencies, updated.start.dependencies if withdraw else current.dependencies)
            self.assertEqual(flow.capture(self.path), final)
        self.assertEqual(final.count, 10)

    def test_preference_is_pinned_through_final_ui_check(self):
        self.preference()
        self.decide('allow')
        capture = flow.capture
        checks = []

        def capture_with_writer(path):
            checks.append(path)
            if len(checks) == 2:
                with patch.object(sqlite3, 'connect', partial(sqlite3.connect, timeout=0)):
                    with self.assertRaisesRegex(sqlite3.OperationalError, 'locked'):
                        self.decide('withdraw')
            return capture(path)

        with patch.object(flow, 'capture', capture_with_writer):
            current = flow.candidate(self.path, A, self.service, self.heads)
        self.assertEqual(checks, [self.path, self.path])
        self.assertEqual(current.minute, 555)
        self.decide('withdraw')
        self.assertIsNone(flow.candidate(self.path, A, self.service, self.heads).minute)

    def test_rejection_keeps_time_but_changes_basis(self):
        original = flow.read(flow.snapshot(self.path, self.first), A)
        observe(self.restore(A), self.a, 'rejected', state_code='minute-575')
        rejected = flow.read(flow.snapshot(self.path, flow.capture(self.path)), A)
        self.assertIs(rejected.applied, False)
        self.assertEqual(original.start.minute, rejected.start.minute)
        self.assertNotEqual(original.start.dependencies, rejected.start.dependencies)

    def test_wrong_time_or_missing_receipt(self):
        observe(self.restore(A), self.a, 'applied', state_code='minute-925')
        with self.assertRaisesRegex(ValueError, 'conflicts'):
            flow.read(flow.snapshot(self.path, flow.capture(self.path)), A)
        for bad in (replace(self.first, count=100), replace(self.first, ledger_head_hash='f'*64)):
            with self.assertRaisesRegex(ValueError, 'divergent'):
                flow.snapshot(self.path, bad)
        with self.assertRaises(ValueError):
            flow.read(flow.snapshot(self.path, self.first), replace(A, initial=530))
