"""Synthetic signed schedule replay; no access to an installed model or user journal."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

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

    def test_invalid_minutes_and_previous_day_do_not_schedule(self):
        self.sign(self.note('notice-a', 10))
        self.sign(self.note('lead', 15))
        old = self.reader.prepare(self.pins)
        self.assertIsNone(self.reader.read(self.pins, old).minute)
        self.sign(self.note('notice-b', 1440))
        with self.assertRaisesRegex(ValueError, 'minutes'):
            self.reader.read(self.pins, old)
