from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from scripts import audit_spora_learning_eligibility as inventory
from scripts import spora_feedback as feedback
from scripts import spora_feedback_review as review
from scripts.probe_spora_feedback_review import simulate
from spora.event_ledger import EventLedger, digest
from spora.generation_trace import GenerationTrace, witness_value
from spora.trace_witness import WitnessAuthority
from spora.value_experience import ValueExperienceStore
from tests.test_spora_generation_trace import Tokenizer


class InventoryTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root/'private.jsonl'

    def files(self):
        return {p.name: p.read_bytes() for p in self.root.iterdir()}

    def test_missing_empty_incomplete_legacy_and_orphan(self):
        self.assertEqual(inventory.inspect(self.path)['status'], 'missing_source')
        self.assertEqual(self.files(), {})
        for data, status in ((b'', 'empty_source'), (b'{bad}\n', 'inconsistent_evidence'),
                             (b'{"kind":"value_experience"}', 'inconsistent_evidence'),
                             (b'{"kind":"value_experience"}\n', 'unverified_source')):
            self.path.write_bytes(data)
            before = self.files()
            result = inventory.inspect(self.path)
            self.assertEqual(result['status'], status)
            self.assertIsNone(result['active_permissions'])
            self.assertEqual(self.files(), before)
        self.path.with_suffix('.review.sqlite3').write_bytes(b'bad')
        self.assertEqual(inventory.inspect(self.path)['status'], 'inconsistent_evidence')

    def seed(self):
        self.tok = Tokenizer()
        self.owner = Ed25519PrivateKey.generate()
        witness = Ed25519PrivateKey.generate()
        key = witness.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
        self.keyfile = self.root/'witness.json'
        self.keyfile.write_text(json.dumps(dict(public_key=key.hex(), fingerprint=digest(key))), encoding='utf8')
        db = self.path.with_suffix('.generation.sqlite3')
        self.store = ValueExperienceStore(self.path, before_append=lambda e: witness_value(db, self.path, e))
        ctx = dict(base_sha256=digest(b'model'), options={}, route='off', facts=[], record_experience=True,
                   question_sha256=digest(b'private question'))
        trace = GenerationTrace(db, self.tok, [1], native=True, count=1, streamed=False,
                                context=ctx, witness=WitnessAuthority(witness))
        trace.finish([[1, 3, 2, 4, 0]])
        self.generation = trace.commit(0)['event_hash']
        self.experience = self.store.record_experience('private question', 'final', provenance_route='off',
            provenance_facts=[], generation_event_hash=self.generation)
        self.service = review.Review(self.path, self.tok, self.owner.public_key(), witness_public_key=self.keyfile)
        self.refresh()

    def refresh(self):
        head, self.book, _ = feedback.load(self.path, self.tok, witness_public_key=self.keyfile)
        self.pins = review.Heads(head, self.book.head, self.pins.decision if hasattr(self, 'pins') else '')

    def read(self, status, **changed):
        args = dict(tokenizer=self.tok, pins=self.pins, public=self.owner.public_key(), witness_public_key=self.keyfile)
        args.update(changed)
        before = self.files()
        report = inventory.inspect(self.path, **args)
        self.assertEqual(before, self.files())
        self.assertEqual(report['status'], status)
        self.assertFalse(report['training_authorized'])
        for private in ('private', 'final', 'draft', 'sensitive', self.generation, self.pins.trace):
            self.assertNotIn(private, json.dumps(report))
        return report

    def submit(self, previous=None, *, scope='correction', action='note'):
        ref, _ = self.book.submit(self.generation, scope, previous=previous, action=action,
                                  text='sensitive' if action == 'note' else None)
        self.pins = replace(self.pins, feedback=self.book.head)
        return ref

    def decide(self, ref, action='allow'):
        card = self.service.prepare(self.pins, ref, action)
        envelope = simulate(self.service, self.pins, card, review.fingerprint(card), self.owner)
        head, _ = self.service.accept(self.pins, envelope)
        self.pins = replace(self.pins, decision=head)

    def test_signed_sequence_correction_withdrawal_and_stale_heads(self):
        self.seed()
        self.assertIsNone(self.read('missing_independent_pins', pins=None)['active_permissions'])
        self.assertIsNone(self.read('missing_witness_key', witness_public_key=None)['active_permissions'])
        self.assertEqual(self.read('no_explicit_feedback')['active_permissions'], 0)
        first = self.submit()
        self.assertEqual(self.read('feedback_unapproved')['verified']['current_without_approval'], 1)
        self.decide(first)
        old = self.pins
        report = self.read('active_review')
        self.assertEqual(report['runtime']['feedback'], 0)
        self.assertTrue(report['verified']['signed_generation'])
        self.assertEqual(report['verified']['active_scopes'], {'correction': 1})
        second = self.submit(first)
        self.assertEqual(self.read('approval_invalidated')['verified']['inactive_approvals'], 1)
        self.assertIsNone(self.read('inconsistent_evidence', pins=old)['active_permissions'])
        self.decide(second, 'replace')
        self.assertEqual(self.read('active_review')['active_permissions'], 1)
        self.decide(second, 'withdraw')
        report = self.read('approval_withdrawn')
        self.assertEqual(report['active_permissions'], 0)
        self.assertEqual(report['verified']['decision_withdrawals'], 1)
        self.assertIsNone(self.read('inconsistent_evidence', public=Ed25519PrivateKey.generate().public_key())['active_permissions'])

    def test_runtime_observation_suspends_but_does_not_withdraw(self):
        self.seed()
        self.decide(self.submit())
        self.store.record_feedback(self.experience, '不对')
        self.refresh()
        report = self.read('approval_invalidated')
        self.assertEqual(report['runtime']['feedback'], 1)
        self.assertEqual(report['verified']['runtime_signals'], 1)
        self.assertEqual(report['verified']['decision_withdrawals'], 0)

    def test_withdrawing_one_scope_preserves_an_unrelated_approval(self):
        self.seed()
        correction = self.submit()
        self.decide(correction)
        self.decide(self.submit(scope='preference'))
        self.assertEqual(self.read('active_review')['active_permissions'], 2)
        self.decide(correction, 'withdraw')
        report = self.read('active_review')
        self.assertEqual(report['verified']['active_scopes'], {'preference': 1})
        self.assertEqual(report['verified']['decision_withdrawals'], 1)
        self.assertEqual(report['active_permissions'], len(self.service.active(self.pins)))

    def test_mismatched_witness_key_and_missing_decision_ledger(self):
        self.seed()
        self.decide(self.submit())
        wrong = self.root/'wrong.json'
        raw = Ed25519PrivateKey.generate().public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
        wrong.write_text(json.dumps(dict(public_key=raw.hex(), fingerprint=digest(raw))), encoding='utf8')
        result = self.read('inconsistent_evidence', witness_public_key=wrong)
        self.assertIsNone(result['active_permissions'])
        self.service.path.unlink()
        self.assertIsNone(self.read('inconsistent_evidence')['active_permissions'])

    def test_feedback_cli_accepts_signed_witness_and_note_withdrawal(self):
        self.seed()
        args = feedback.parser().parse_args([str(self.path), '--witness-public-key', str(self.keyfile), 'list'])
        self.assertEqual(len(feedback.run(args, self.tok, StringIO())['turns']), 1)
        self.submit(self.submit(), action='withdraw')
        self.assertEqual(self.read('no_current_feedback')['verified']['note_withdrawals'], 1)

    def test_corrupt_database_and_unrelated_hash_chain_are_not_witnesses(self):
        self.seed()
        self.submit()
        self.book.path.write_bytes(b'not sqlite')
        self.assertIsNone(self.read('inconsistent_evidence')['active_permissions'])
        self.book.path.unlink()
        other = self.root/'other.sqlite3'
        with EventLedger.create(other) as db:
            db.append('wrong', {}, event_id='x', source='runtime', idempotency_key='test')
            head = db.verify()['head_hash']
        other.replace(self.path.with_suffix('.generation.sqlite3'))
        self.read('inconsistent_evidence', pins=review.Heads(head, '', ''))

    def test_active_wal_and_change_during_replay(self):
        self.seed()
        ref = self.submit()
        with EventLedger.open(self.book.path):
            self.submit(ref)
            self.assertTrue(Path(str(self.book.path)+'-wal').stat().st_size)
            self.assertEqual(self.read('feedback_unapproved')['verified']['explicit_events'], 2)
        self.decide(self.book.head)
        read = inventory._read

        def change(*args):
            status = read(*args)
            self.submit(scope='preference')
            return status

        with patch.object(inventory, '_read', side_effect=change):
            report = inventory.inspect(self.path, tokenizer=self.tok, pins=self.pins,
                                       public=self.owner.public_key(), witness_public_key=self.keyfile)
        self.assertEqual(report['status'], 'source_changed')
        self.assertIsNone(report['active_permissions'])
        self.assertNotIn('verified', report)
