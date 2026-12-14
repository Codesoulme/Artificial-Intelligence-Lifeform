from io import StringIO
import json
import unittest
from unittest.mock import patch

from scripts import spora_feedback as cli
from spora.event_ledger import EventLedger
from spora import research_feedback_permission as permission
from tests import test_spora_generation_trace as traces
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey


class ExplicitFeedbackTests(unittest.TestCase):
    def conversation(self):
        fixture = traces.GenerationTraceTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        store, key = fixture.witnessed(legacy=True)
        fixture.path = fixture.path.rename(store.path.with_suffix('.generation.sqlite3'))
        return store, key, fixture.tok

    def setUp(self):
        self.store, self.key, self.tok = self.conversation()
        self.head, self.book, records = cli.load(self.store.path, self.tok)
        self.ref, = records
        self.owner = Ed25519PrivateKey.generate()

    def command(self, *args, text=''):
        parsed = cli.parser().parse_args([str(self.store.path), *args])
        return cli.run(parsed, self.tok, StringIO(text))

    def grant(self, ref, scope):
        body = permission.statement(self.book.index[ref], scope, 'allow', parent='', previous=None)
        entry = permission.sign(body, self.owner)
        return dict(decisions=[entry], trusted_key=self.owner.public_key(), expected_head=permission.fingerprint(entry))

    def test_neutral_text_is_not_an_implicit_permission_or_a_prompt(self):
        before = self.store.path.read_bytes()
        self.assertEqual(len(self.command('list')['turns']), 1)
        self.assertFalse(self.book.path.exists())
        receipt = self.command('note', self.ref, 'correction', '--trace-head', self.head,
                               '--previous', 'new', text='日期为周三。\n')
        self.assertEqual(self.store.path.read_bytes(), before)
        self.assertNotIn('日期', json.dumps(self.command('list'), ensure_ascii=False))
        shown, = self.command('show', self.ref)['turns']
        self.assertEqual(shown['notes']['correction']['text'], '日期为周三。')
        self.assertNotIn('draft', str(shown))
        result = self.command('review', receipt['note'], '--trace-head', self.head,
                              '--feedback-head', receipt['feedback_head'])
        self.assertNotIn('signature', str(result))
        self.assertEqual(result['unsigned_evidence']['generation'], self.ref)

    def test_wrong_conversation_identical_input_and_late_retry(self):
        other, _, tok = self.conversation()
        _, unrelated, _ = cli.load(other.path, tok)
        with self.assertRaisesRegex(ValueError, 'Unknown'):
            unrelated.submit(self.ref, 'correction', previous=None, text='date')
        first, _ = self.book.submit(self.ref, 'correction', previous=None, text='date')
        other_ref, _ = self.book.submit(self.ref, 'preference', previous=None, text='date')
        self.assertNotEqual(first, other_ref)
        latest, _ = self.book.submit(self.ref, 'correction', previous=first, text='date')
        self.assertEqual(self.book.submit(self.ref, 'correction', previous=None, text='date'), (first, True))
        self.assertFalse(self.book.current(first))
        self.assertTrue(self.book.current(latest))
        with self.assertRaisesRegex(ValueError, 'Stale'):
            self.book.submit(self.ref, 'correction', previous=first, text='different')

    def test_interrupted_receipt_after_sqlite_commit_is_idempotent(self):
        append = EventLedger.append

        def interrupt(ledger, *args, **kwargs):
            append(ledger, *args, **kwargs)
            raise InterruptedError('lost acknowledgement')

        with patch.object(EventLedger, 'append', interrupt), self.assertRaises(InterruptedError):
            self.book.submit(self.ref, 'preference', previous=None, text='short')
        _, reopened, _ = cli.load(self.store.path, self.tok)
        pin, duplicate = reopened.submit(self.ref, 'preference', previous=None, text='short')
        self.assertTrue(duplicate)
        self.assertEqual(list(reopened.index), [pin])

    def test_withdrawal_suspends_signed_dependency_and_cannot_revive_it(self):
        pin, _ = self.book.submit(self.ref, 'correction', previous=None, text='first')
        args = self.grant(pin, 'correction')
        self.assertTrue(self.book.permissions(**args))
        with self.assertRaisesRegex(ValueError, 'scope mismatch'):
            self.book.permissions(**self.grant(pin, 'preference'))
        self.book.submit(self.ref, 'preference', previous=None, text='first')
        self.assertTrue(self.book.permissions(**args))
        undo, _ = self.book.submit(self.ref, 'correction', action='withdraw', previous=pin)
        self.assertFalse(self.book.permissions(**args))
        self.book.submit(self.ref, 'correction', previous=undo, text='first')
        self.assertFalse(self.book.permissions(**args))
        with self.assertRaisesRegex(ValueError, 'current'):
            self.command('review', pin, '--trace-head', self.head, '--feedback-head', self.book.head)

    def test_new_runtime_signal_suspends_but_never_reassigns_a_grant(self):
        pin, _ = self.book.submit(self.ref, 'preference', previous=None, text='brief')
        args = self.grant(pin, 'preference')
        self.store.record_feedback(self.key, '不对')
        with self.assertRaisesRegex(ValueError, 'head'):
            self.command('note', self.ref, 'correction', '--trace-head', self.head, '--previous', 'new', text='new')
        _, latest, _ = cli.load(self.store.path, self.tok)
        self.assertFalse(latest.permissions(**args))
        self.assertFalse(latest.current(pin))
        next_pin, _ = latest.submit(self.ref, 'preference', previous=pin, text='brief')
        self.assertTrue(latest.current(next_pin))
        self.assertFalse(latest.permissions(**args))

    def test_unknown_outcomes_and_empty_notes_are_not_teaching_examples(self):
        for scope, text, outcome in [('outcome', 'x', None), ('correction', 'x', 'mixed'),
                                     ('preference', '\n', None), ('other', 'x', None)]:
            with self.assertRaises(ValueError):
                self.book.submit(self.ref, scope, text=text, outcome=outcome, previous=None)
        pin, _ = self.book.submit(self.ref, 'outcome', text='waiting', previous=None, outcome='unknown')
        self.assertFalse(self.book.current(pin))
        with self.assertRaisesRegex(ValueError, 'reviewable'):
            self.grant(pin, 'outcome')

    def test_parallel_snapshot_and_pinned_feedback_head(self):
        pin, _ = self.book.submit(self.ref, 'correction', text='first', previous=None)
        _, another, _ = cli.load(self.store.path, self.tok)
        another.submit(self.ref, 'correction', text='next', previous=pin)
        with self.assertRaisesRegex(ValueError, 'reload'):
            self.book.submit(self.ref, 'correction', text='competing', previous=pin)
        with self.assertRaisesRegex(ValueError, 'reload'):
            self.book.permissions(**self.grant(pin, 'correction'))
        with self.assertRaisesRegex(ValueError, 'head mismatch'):
            cli.load(self.store.path, self.tok, feedback_head=pin)

    def test_tampered_local_text_is_not_displayed(self):
        self.book.submit(self.ref, 'correction', text='first', previous=None)
        with EventLedger.open(self.book.path) as ledger:
            ledger.connection.execute("UPDATE events SET payload='{}'")
            ledger.connection.commit()
        with self.assertRaisesRegex(ValueError, 'hash'):
            self.command('show', self.ref)
