from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime, timezone
from threading import Barrier
import unittest
from unittest.mock import patch

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from spora import learning_execution_permit as permit
from spora.event_ledger import EventLedger, canonical, digest
from spora.research_source_receipt import create_ed25519_receipt
from tests import test_spora_learning_eligibility as eligibility


WINDOW = dict(not_before_utc='2026-12-16T00:00:00Z', expires_at_utc='2026-12-17T00:00:00Z')
NOW = datetime(2026, 12, 16, 12, tzinfo=timezone.utc)
JOB = dict(parent_checkpoint_sha256=digest(b'parent'), candidate_config_sha256=digest(b'config'),
           purpose='isolated-correction', policy_version='research-v1')


class PermitTests(unittest.TestCase):
    def setUp(self):
        self.key = Ed25519PrivateKey.generate()
        self.binding = dict(JOB, use_head=digest(b'initial'), source_set_sha256=digest(b'sources'), trace_head=digest(b'trace'),
                            feedback_head=digest(b'feedback'), decision_head=digest(b'review'))
        self.body = permit.build_permit(binding=self.binding, **WINDOW)
        self.envelope = permit.sign_permit(self.body, self.key)

    def verify(self, **changes):
        args = dict(public_key=self.key.public_key(), binding=self.binding, current_time=NOW)
        return permit.verify_permit(self.envelope, **(args | changes))

    def test_exact_binding_and_signature(self):
        self.assertEqual(self.verify(), digest(canonical(self.body).encode()))
        for name in self.binding:
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'does not bind'):
                self.verify(binding=self.binding | {name: digest(b'other')})
        with self.assertRaisesRegex(ValueError, 'untrusted'):
            self.verify(public_key=Ed25519PrivateKey.generate().public_key())
        self.envelope['body']['nonce'] = digest(b'changed')
        with self.assertRaisesRegex(ValueError, 'untrusted'):
            self.verify()

    def test_window_is_half_open_and_timezone_required(self):
        self.assertEqual(self.verify(current_time=WINDOW['not_before_utc']), self.verify())
        for value in ('2026-12-15T23:59:59Z', WINDOW['expires_at_utc'], '2026-12-16', NOW.replace(tzinfo=None)):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.verify(current_time=value)

    def test_malformed_even_when_signed(self):
        for changes in (dict(nonce=''), dict(purpose=' '), dict(policy_version=False), dict(extra='x'),
                        dict(trace_head='+' + 'a'*63), dict(expires_at_utc=WINDOW['not_before_utc'])):
            body = self.body | changes
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                permit.sign_permit(body, self.key)
            receipt = create_ed25519_receipt(canonical(body), source_kind='document', private_key=self.key,
                                             signer_id=permit.PERMIT_FORMAT)
            self.envelope = dict(body=body, receipt=receipt)
            with self.assertRaises(ValueError):
                self.verify()

    def test_noncanonical_receipts_rejected(self):
        receipt = self.envelope['receipt']
        for change in (dict(extra='unsigned'), dict(signature=receipt['signature']+'!'), dict(signature=None)):
            self.envelope['receipt'] = receipt | change
            with self.assertRaises(ValueError):
                self.verify()


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        f = self.fixture = eligibility.InventoryTests()
        f.setUp()
        self.addCleanup(f.doCleanups)
        f.seed()
        self.ref = f.submit()
        f.decide(self.ref)
        self.links = [(f.pins.decision, self.ref, 'correction')]
        self.key = Ed25519PrivateKey.generate()
        self.ledger = permit.PermitUseLedger(f.root/'uses.sqlite3')
        self.initial = self.ledger.initialize()
        self.clock = self.enterContext(patch.object(permit, '_now', return_value=NOW))
        self.envelope = self.issue()

    def issue(self):
        f = self.fixture
        with permit.reviewed_binding(f.service, f.pins, self.links, use_head=self.head(), **JOB) as binding:
            return permit.sign_permit(permit.build_permit(binding=binding, **WINDOW), self.key)

    def consume(self, **changes):
        f = self.fixture
        args = dict(envelope=self.envelope, public_key=self.key.public_key(), review=f.service,
                    pins=f.pins, dependencies=self.links, job=JOB, expected_head=self.initial)
        return self.ledger.consume(**(args | changes))

    def head(self):
        with EventLedger.open(self.ledger.path) as ledger:
            return ledger.verify()['head_hash']

    def test_failed_checks_do_not_spend_permit(self):
        for changes in (dict(dependencies=[]), dict(dependencies=self.links*2),
                        dict(dependencies=[(*self.links[0][:2], 'preference')]),
                        dict(public_key=self.fixture.owner.public_key()),
                        dict(job=JOB | {'candidate_config_sha256': digest(b'changed')})):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.consume(**changes)
            self.assertEqual(self.head(), self.initial)
        self.clock.return_value = datetime(2026, 12, 17, tzinfo=timezone.utc)
        with self.assertRaisesRegex(ValueError, 'expired'):
            self.consume()
        self.clock.return_value = NOW
        self.assertEqual(self.consume()['execution_event_hash'], self.head())

    def test_reopen_resign_and_nonce_reuse(self):
        head = self.consume()['execution_event_hash']
        self.ledger = permit.PermitUseLedger(self.ledger.path)
        body = self.envelope['body']
        with self.assertRaisesRegex(ValueError, 'use_head'):
            self.consume(envelope=permit.sign_permit(body, self.key), expected_head=head)
        with self.assertRaisesRegex(ValueError, 'already consumed'):
            self.consume(envelope=permit.sign_permit(body | {'use_head': head}, self.key), expected_head=head)
        self.assertEqual(self.head(), head)
        self.assertNotEqual(self.consume(envelope=self.issue(), expected_head=head)['execution_event_hash'], head)

    def test_second_ledger_cannot_spend_same_permit(self):
        self.consume()
        self.ledger = permit.PermitUseLedger(self.fixture.root/'other.sqlite3')
        other = self.ledger.initialize()
        with self.assertRaisesRegex(ValueError, 'use_head'):
            self.consume(expected_head=other)
        self.assertEqual(self.head(), other)

    def test_changed_subset_of_current_permissions(self):
        f = self.fixture
        ref = f.submit(scope='preference')
        f.decide(ref)
        self.links.append((f.pins.decision, ref, 'preference'))
        self.envelope = self.issue()
        with self.assertRaisesRegex(ValueError, 'source_set'):
            self.consume(dependencies=self.links[:1])
        use = self.consume(dependencies=reversed(self.links))
        self.assertEqual(use['source_set_sha256'], self.envelope['body']['source_set_sha256'])
        with EventLedger.open(self.ledger.path) as db:
            payload = canonical(db.events())
        for text in ('sensitive', 'private question', self.ref, f.pins.trace, f.pins.decision):
            self.assertNotIn(text, payload)

    def test_correction_and_stale_snapshot(self):
        f = self.fixture
        old = f.pins
        f.submit(self.ref)
        for pins in (old, f.pins):
            with self.assertRaises(ValueError):
                self.consume(pins=pins)
        self.assertEqual(self.head(), self.initial)

    def test_withdrawal_invalidates_even_a_signed_permit(self):
        self.fixture.decide(self.ref, 'withdraw')
        with self.assertRaisesRegex(ValueError, 'inactive'):
            self.consume()
        self.assertEqual(self.head(), self.initial)

    def test_missing_witness_key_and_runtime_change(self):
        f = self.fixture
        f.service.witness_public_key = None
        with self.assertRaisesRegex(ValueError, 'witness'):
            self.consume()
        f.service.witness_public_key = f.keyfile
        f.store.record_feedback(f.experience, '不对')
        f.refresh()
        with self.assertRaisesRegex(ValueError, 'inactive'):
            self.consume()
        self.assertEqual(self.head(), self.initial)

    def test_competing_consumers_have_one_winner(self):
        barrier = Barrier(2)

        def compete():
            barrier.wait(timeout=10)
            try:
                return self.consume()['execution_event_hash']
            except (RuntimeError, ValueError) as exc:
                if 'Another process' not in str(exc) and 'head mismatch' not in str(exc):
                    raise
                return None

        with ThreadPoolExecutor(2) as pool:
            tasks = [pool.submit(compete) for _ in range(2)]
            self.assertCountEqual([task.result(timeout=15) for task in tasks], [None, self.head()])

    def test_rollback_detected_with_retained_head_and_no_auto_recreation(self):
        path = self.ledger.path
        empty = path.read_bytes()
        head = self.consume()['execution_event_hash']
        path.write_bytes(empty)
        with self.assertRaisesRegex(ValueError, 'head mismatch'):
            self.consume(expected_head=head)
        with self.assertRaises(FileExistsError):
            self.ledger.initialize()
        path.unlink()
        with self.assertRaises(FileNotFoundError):
            self.consume(expected_head=head)
        self.assertFalse(path.exists())

    def test_outcome_matches_independent_observations(self):
        use = self.consume()
        key = Ed25519PrivateKey.generate()
        observed = dict(actual_source_set_sha256=use['source_set_sha256'], status='completed',
                        candidate_sha256=digest(b'candidate'), parameter_delta_sha256=digest(b'delta'),
                        regression_result_sha256=digest(b'regression'))
        body = permit.build_outcome(use, **observed)
        signed = permit.sign_outcome(body, key)
        args = dict(public_key=key.public_key(), use=use, **observed)
        self.assertEqual(permit.verify_outcome(signed, **args), body)
        for name in body.keys() - {'format'}:
            changed = body | {name: 'failed' if name == 'status' else digest(b'wrong')}
            with self.subTest(name=name), self.assertRaises(ValueError):
                permit.verify_outcome(permit.sign_outcome(changed, key), **args)
        with self.assertRaises(ValueError):
            permit.verify_outcome(signed, **(args | {'public_key': self.key.public_key()}))
        altered = deepcopy(signed)
        altered['body']['status'] = 'stopped'
        with self.assertRaises(ValueError):
            permit.verify_outcome(altered, **args)

    def test_interrupted_run_needs_no_invented_weights(self):
        use = self.consume()
        for status in ('failed', 'stopped'):
            body = permit.build_outcome(use, status=status, actual_source_set_sha256=use['source_set_sha256'])
            self.assertIsNone(body['candidate_sha256'])
            with self.assertRaises(ValueError):
                permit.sign_outcome(body | {'status': 'completed'}, self.key)
        with self.assertRaises(ValueError):
            permit.build_outcome(use, status='unknown', actual_source_set_sha256=use['source_set_sha256'])
