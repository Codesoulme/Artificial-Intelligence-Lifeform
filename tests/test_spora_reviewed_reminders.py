"""Synthetic signed schedule replay; no access to an installed model or user journal."""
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
from scripts import spora_reviewed_reminders as trial
from scripts.probe_spora_feedback_review import simulate
from spora.event_ledger import digest
from spora.generation_trace import GenerationTrace, witness_value
from spora.research_feedback_permission import fingerprint, supported
from spora.value_experience import ValueExperienceStore
from tests.test_spora_generation_trace import Tokenizer


class ScheduleTokens(Tokenizer):
    tokens = Tokenizer.tokens + list(trial.SOURCES)


def rebuild(journal, public, pins):
    service = review.Review(journal, ScheduleTokens(), Ed25519PublicKey.from_public_bytes(public))
    reader = trial.Reminders(service)
    return reader.read(pins, reader.prepare(pins))


def recover(journal, public, pins, receipt, session, expected_digest):
    service = review.Review(journal, ScheduleTokens(), Ed25519PublicKey.from_public_bytes(public))
    key = dict(session=session, expected_digest=expected_digest)
    return receipt.replay(**key), receipt.resume(service, pins, **key)


def consume_cold(journal, public, pins, receipt, key):
    service = review.Review(journal, ScheduleTokens(), Ed25519PublicKey.from_public_bytes(public))
    used = []
    accepted = receipt.consume(service, pins, record=used.append, **key)
    return accepted, used


class ReminderTests(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        journal = Path(root.name)/'isolated.jsonl'
        path = journal.with_suffix('.generation.sqlite3')
        store = ValueExperienceStore(journal, before_append=lambda e: witness_value(path, journal, e))
        tok = ScheduleTokens()
        self.turns = {}
        for name in trial.SOURCES:
            prompt = tok.encode(name) + tok.encode('</think>')
            ctx = dict(route=trial.ROUTE, synthetic=True, record_experience=True,
                       question_sha256=digest(name.encode()), facts=[])
            trace = GenerationTrace(path, tok, prompt, native=False, count=1, streamed=False, context=ctx)
            trace.finish([prompt + tok.encode('final') + [tok.eos_token_id]])
            ref = trace.commit(0)['event_hash']
            store.record_experience(name, 'final', provenance_route=trial.ROUTE, provenance_facts=[],
                                    generation_event_hash=ref)
            self.turns[name] = ref
        self.owner = Ed25519PrivateKey.generate()
        self.service = review.Review(journal, tok, self.owner.public_key())
        head, self.book, _ = review.load(journal, tok)
        self.pins = review.Heads(head, self.book.head, '')
        self.reader = trial.Reminders(self.service)

    def note(self, name, value, previous=None, scope=None):
        scope = scope or ('preference' if name == 'lead' else 'correction')
        ref, _ = self.book.submit(self.turns[name], scope, previous=previous, text=str(value))
        self.pins = replace(self.pins, feedback=self.book.head)
        return ref

    def sign(self, ref, action='allow'):
        card = self.service.prepare(self.pins, ref, action)
        signed = simulate(self.service, self.pins, card, fingerprint(card), self.owner)
        pin, duplicate = self.service.accept(self.pins, signed)
        self.assertFalse(duplicate)
        self.pins = replace(self.pins, decision=pin)
        return pin, ref, card['decision']['scope']

    def test_three_arms_and_rebuild(self):
        a, b = self.note('notice-a', 600), self.note('notice-b', 600)
        lead, other = self.note('lead', 15), self.note('other', 930)
        public = self.owner.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
        scores = [0, 0, 0]
        previous = None
        unrelated = self.sign(other)

        def check(expected, *deps):
            nonlocal previous
            rows = trial.sources(self.service, self.pins)
            self.assertEqual(rows['other'], trial.Reading(930, (unrelated,)))
            direct = trial.reminder(rows['start'], rows['lead'])
            if previous is not None:
                with self.assertRaisesRegex(ValueError, 'Stale'):
                    self.reader.read(self.pins, previous)
            previous = self.reader.prepare(self.pins)
            live = self.reader.read(self.pins, previous)
            self.assertEqual(live.minute, expected)
            self.assertCountEqual(live.dependencies, deps)
            self.assertEqual(live, direct)
            cold = pool.submit(rebuild, self.service.journal, public, self.pins).result(timeout=60)
            self.assertEqual(live, cold)
            for i, prediction in enumerate((None, direct.minute, live.minute)):
                scores[i] += prediction == expected
            return live

        with ProcessPoolExecutor(max_workers=1, mp_context=get_context('spawn')) as pool:
            check(None)
            da = self.sign(a)
            check(None, da)
            dl = self.sign(lead)
            first = check(585, da, dl)
            db = self.sign(b)
            check(585, da, db, dl)
            stale = self.pins
            self.sign(a, 'withdraw')
            with self.assertRaises(ValueError):
                self.reader.read(stale, previous)
            check(585, db, dl)
            self.assertFalse(supported(self.service.active(self.pins), first.dependencies))
            new = self.note('notice-a', 660, a)
            dc = self.sign(new)
            # The surviving pair is still signed, but a competing time now blocks the reminder.
            self.assertTrue(supported(self.service.active(self.pins), (db, dl)))
            check(None, db, dc, dl)
            self.sign(b, 'withdraw')
            check(645, dc, dl)
            revised = self.note('lead', 30, lead)
            check(None, dc)
            dr = self.sign(revised, 'replace')
            check(630, dc, dr)
            same = self.note('lead', 30, revised)
            check(None, dc)
            ds = self.sign(same, 'replace')
            check(630, dc, ds)
            self.sign(new, 'withdraw')
            check(None, ds)
        self.assertEqual(scores, [6, 12, 12])

    def test_unrelated_and_wrong_scope_do_not_change_candidate(self):
        self.sign(self.note('notice-a', 600))
        self.sign(self.note('lead', 15))
        old = self.reader.prepare(self.pins)
        self.sign(self.note('notice-b', 660, scope='preference'))
        self.sign(self.note('other', 930))
        self.assertEqual(self.reader.read(self.pins, old).minute, 585)
        self.assertEqual(self.reader.prepare(self.pins), old)
        with self.assertRaisesRegex(ValueError, 'Stale'):
            self.reader.read(self.pins, 'not the handle')

    def test_equal_derived_time_does_not_restore_old_support(self):
        start = self.note('notice-a', 600)
        lead = self.note('lead', 15)
        self.sign(start)
        self.sign(lead)
        initial = self.reader.prepare(self.pins)
        first = self.reader.read(self.pins, initial)
        self.assertEqual(first.minute, 585)
        public = self.owner.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)

        def check(stale, expected, *deps):
            with self.assertRaisesRegex(ValueError, 'Stale'):
                self.reader.read(self.pins, stale)
            current = self.reader.prepare(self.pins)
            self.assertNotEqual(current, stale)
            actual = self.reader.read(self.pins, current)
            self.assertEqual(actual.minute, expected)
            self.assertCountEqual(actual.dependencies, deps)
            self.assertEqual(actual, rebuild(self.service.journal, public, self.pins))
            return current

        # Both changes arrive before the next read. The net minute does not change.
        shifted = self.note('notice-a', 660, start)
        longer = self.note('lead', 75, lead)
        ds, dl = self.sign(shifted, 'replace'), self.sign(longer, 'replace')
        shifted_handle = check(initial, 585, ds, dl)
        self.assertFalse(supported(self.service.active(self.pins), first.dependencies))

        # Return to the original numbers with new evidence, then withdraw the time.
        restored = self.note('notice-a', 600, shifted)
        original_lead = self.note('lead', 15, longer)
        dr, dp = self.sign(restored, 'replace'), self.sign(original_lead, 'replace')
        restored_handle = check(shifted_handle, 585, dr, dp)
        with self.assertRaisesRegex(ValueError, 'Stale'):
            self.reader.read(self.pins, initial)
        self.sign(restored, 'withdraw')
        check(restored_handle, None, dp)
        self.assertFalse(supported(self.service.active(self.pins), first.dependencies))

    def test_receipt_binds_session_sources_and_calculation(self):
        self.sign(self.note('notice-a', 825))
        self.sign(self.note('lead', 20))
        with self.assertRaisesRegex(ValueError, 'Missing session'):
            trial.SessionReceipt.capture(self.service, self.pins, session=' ')
        a, b = [trial.SessionReceipt.capture(self.service, self.pins, session=s) for s in ('a', 'b')]
        self.assertEqual(a.result_hash, b.result_hash)
        self.assertNotEqual(a.digest(), b.digest())
        wrong = replace(a, result_hash='wrong')
        for receipt in (b, replace(a, heads=replace(a.heads, decision='')),
                        replace(a, start=replace(a.start, minute=826)),
                        replace(a, lead=replace(a.lead, dependencies=())), wrong):
            with self.assertRaisesRegex(ValueError, 'Wrong session'):
                receipt.resume(self.service, self.pins, session='a', expected_digest=a.digest())
        with self.assertRaisesRegex(ValueError, 'Wrong session'):
            a.replay(session='b', expected_digest=a.digest())
        with self.assertRaisesRegex(ValueError, 'Wrong session'):
            a.replay(session='a', expected_digest=b.digest())
        with self.assertRaisesRegex(ValueError, 'Historical calculation'):
            wrong.replay(session='a', expected_digest=wrong.digest())

    def test_past_and_current_diverge_across_restart_and_reapproval(self):
        a = self.note('notice-a', 825)
        da = self.sign(a)
        dl = self.sign(self.note('lead', 20))
        past = trial.Reading(805, (da, dl))
        receipt = trial.SessionReceipt.capture(self.service, self.pins, session='a')
        key = dict(session='a', expected_digest=receipt.digest())
        scores = [0, 0, 0]

        def check(minute, applies, *deps):
            rows = trial.sources(self.service, self.pins)
            direct = trial.reminder(rows['start'], rows['lead'])
            self.assertEqual(receipt.replay(**key), past)
            live, eligible = receipt.resume(self.service, self.pins, **key)
            self.assertEqual(eligible, applies)
            self.assertEqual(live, direct)
            self.assertEqual(live.minute, minute)
            self.assertCountEqual(live.dependencies, deps)
            for i, value in enumerate((None, direct.minute, live.minute)):
                scores[i] += value == minute

        check(805, True, da, dl)
        self.sign(self.note('other', 930))
        check(805, True, da, dl)
        b = self.note('notice-b', 870)
        db = self.sign(b)
        check(None, False, da, db, dl)
        self.sign(b, 'withdraw')
        check(805, True, da, dl)
        before = self.pins
        self.sign(a, 'withdraw')
        with self.assertRaisesRegex(ValueError, 'Decision head mismatch'):
            receipt.resume(self.service, before, **key)
        public = self.owner.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
        with ProcessPoolExecutor(max_workers=1, mp_context=get_context('spawn')) as pool:
            result = pool.submit(recover, self.service.journal, public, self.pins, receipt, **key)
            self.assertEqual(result.result(timeout=60), (past, (trial.Reading(None, (dl,)), False)))
        check(None, False, dl)
        same = self.note('notice-a', 825, previous=a)
        check(None, False, dl)
        new = self.sign(same)
        check(805, False, new, dl)
        fresh = trial.SessionReceipt.capture(self.service, self.pins, session='b')
        self.assertNotEqual(receipt.result_hash, fresh.result_hash)
        self.assertEqual(fresh.resume(self.service, self.pins, session='b', expected_digest=fresh.digest()),
                         (trial.Reading(805, (new, dl)), True))
        self.assertEqual(scores, [3, 7, 7])

    def test_delayed_use_requires_the_same_derivation(self):
        a = self.note('notice-a', 600)
        da = self.sign(a)
        dl = self.sign(self.note('lead', 15))
        receipt = trial.SessionReceipt.capture(self.service, self.pins, session='delayed')
        key = dict(session='delayed', expected_digest=receipt.digest())
        held, valid = receipt.resume(self.service, self.pins, **key)
        self.assertTrue(valid)
        public = self.owner.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
        scores = [0, 0, 0, 0]

        def check(minute, applies, *deps):
            rows = trial.sources(self.service, self.pins)
            direct = trial.reminder(rows['start'], rows['lead'])
            revised, reusable = receipt.resume(self.service, self.pins, **key)
            self.assertEqual(direct.minute, minute)
            self.assertCountEqual(direct.dependencies, deps)
            self.assertEqual((revised, reusable), (direct, applies))
            for i, result in enumerate((None, direct.minute, revised.minute, held.minute)):
                scores[i] += result == minute
            used = []
            accepted = receipt.consume(self.service, self.pins, record=used.append, **key)
            expected = applies, [held] if applies else []
            self.assertEqual((accepted, used), expected)
            cold = pool.submit(consume_cold, self.service.journal, public, self.pins, receipt, key)
            self.assertEqual(cold.result(timeout=60), expected)

        with ProcessPoolExecutor(max_workers=1, mp_context=get_context('spawn')) as pool:
            check(585, True, da, dl)
            self.sign(self.note('other', 930))
            check(585, True, da, dl)
            b = self.note('notice-b', 660)
            db = self.sign(b)
            check(None, False, da, db, dl)
            self.sign(b, 'withdraw')
            check(585, True, da, dl)
            before = self.pins
            self.sign(a, 'withdraw')
            with self.assertRaisesRegex(ValueError, 'Decision head mismatch'):
                receipt.consume(self.service, before, record=self.fail, **key)
            check(None, False, dl)
            new = self.sign(self.note('notice-a', 600, previous=a))
            check(585, False, new, dl)
        self.assertEqual(scores, [2, 6, 6, 4])
        fresh = trial.SessionReceipt.capture(self.service, self.pins, session='new')
        records = []
        self.assertTrue(fresh.consume(self.service, self.pins, session='new',
                                      expected_digest=fresh.digest(), record=records.append))
        self.assertEqual(records, [trial.Reading(585, (new, dl))])

    def test_withdrawal_cannot_commit_inside_local_use(self):
        a = self.note('notice-a', 600)
        self.sign(a)
        self.sign(self.note('lead', 15))
        receipt = trial.SessionReceipt.capture(self.service, self.pins, session='use')
        key = dict(session='use', expected_digest=receipt.digest())
        card = self.service.prepare(self.pins, a, 'withdraw')
        envelope = simulate(self.service, self.pins, card, fingerprint(card), self.owner)
        used = []

        def record(current):
            # Force a real second SQLite connection to contend without sleeping.
            with patch.object(sqlite3, 'connect', partial(sqlite3.connect, timeout=0)):
                with self.assertRaisesRegex(sqlite3.OperationalError, 'locked'):
                    self.service.accept(self.pins, envelope)
            used.append(current.minute)

        self.assertTrue(receipt.consume(self.service, self.pins, record=record, **key))
        self.assertEqual(used, [585])
        pin, duplicate = self.service.accept(self.pins, envelope)
        self.assertFalse(duplicate)
        now = replace(self.pins, decision=pin)
        self.assertFalse(receipt.consume(self.service, now, record=self.fail, **key))

    def test_invalid_minutes_and_previous_day_do_not_schedule(self):
        self.sign(self.note('notice-a', 10))
        self.sign(self.note('lead', 15))
        old = self.reader.prepare(self.pins)
        self.assertIsNone(self.reader.read(self.pins, old).minute)
        self.sign(self.note('notice-b', 1440))
        with self.assertRaisesRegex(ValueError, 'minutes'):
            self.reader.read(self.pins, old)
