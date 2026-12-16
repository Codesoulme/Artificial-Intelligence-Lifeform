from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
import multiprocessing
import os
from threading import Barrier
import unittest

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from scripts.spora_feedback_review import Review
from spora import learning_execution_permit as permit
from spora.event_ledger import EventLedger, canonical, digest
from spora.research_learning_replay import TrialInputs, reconcile
from tests import test_spora_learning_eligibility as eligibility
from tests.test_spora_generation_trace import Tokenizer


def raw(key):
    return key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)


def interrupt(root, pins, initial, envelope, reviewer, issuer, phase, pipe):
    service = Review(root/'private.jsonl', Tokenizer(), Ed25519PublicKey.from_public_bytes(reviewer),
                     witness_public_key=root/'witness.json')
    ledger = permit.PermitUseLedger(root/'uses.sqlite3')
    public = Ed25519PublicKey.from_public_bytes(issuer)
    inputs = TrialInputs.load(root)
    use = inputs.admit(ledger, envelope, public_key=public, review=service, pins=pins, expected_head=initial)
    head = use['execution_event_hash']
    key = Ed25519PrivateKey.generate()
    pipe.send((head, raw(key)))
    if phase == 'registered':
        os._exit(41)
    artifacts = inputs.artifacts()
    for name, data in artifacts.items():
        with (root/name).open('xb') as target:
            target.write(data)
    receipt = permit.sign_outcome(permit.build_outcome(use, **inputs.observed(artifacts)), key)
    (root/'receipt.json').write_bytes(canonical(receipt).encode())
    if phase == 'written':
        os._exit(42)
    result = reconcile(ledger, expected_head=head, envelope=envelope, public_key=public, inputs=inputs,
                       outcome_key=key.public_key(), artifacts=artifacts, incoming=receipt)
    pipe.send(result['head'])
    os._exit(43)


class ReplayTests(unittest.TestCase):
    def setUp(self):
        f = self.f = eligibility.InventoryTests()
        f.setUp()
        self.addCleanup(f.doCleanups)
        f.seed()
        ref = f.submit()
        f.decide(ref)
        self.root = f.root
        files = dict(parent={'unrelated': 'unchanged'}, config={'mode': 'exact-correction'},
                     split=dict(corrections=[ref], regression=['unrelated']),
                     samples=[dict(permission=f.pins.decision, observation=ref,
                                   question='private question', correction='sensitive')])
        for name, value in files.items():
            (self.root/(name + '.json')).write_bytes(canonical(value).encode())
        self.inputs = TrialInputs.load(self.root)
        self.ledger = permit.PermitUseLedger(self.root/'uses.sqlite3')
        self.initial = self.ledger.initialize()
        self.key = Ed25519PrivateKey.generate()
        self.outcome = Ed25519PrivateKey.generate()
        self.envelope = self.issue(self.inputs, self.initial)

    def issue(self, inputs, head):
        now = datetime.now(timezone.utc)
        with permit.reviewed_binding(self.f.service, self.f.pins, inputs.dependencies(), use_head=head,
                                     **inputs.job()) as binding:
            return permit.sign_permit(permit.build_permit(binding=binding,
                not_before_utc=(now - timedelta(minutes=1)).isoformat(),
                expires_at_utc=(now + timedelta(minutes=5)).isoformat()), self.key)

    def admit(self, inputs, **changes):
        args = dict(envelope=self.envelope, public_key=self.key.public_key(), review=self.f.service,
                    pins=self.f.pins, expected_head=self.initial)
        return inputs.admit(self.ledger, **(args | changes))

    def read(self, head, **changes):
        args = dict(expected_head=head, envelope=self.envelope, public_key=self.key.public_key(),
                    inputs=self.inputs, outcome_key=self.outcome.public_key())
        return reconcile(permit.PermitUseLedger(self.ledger.path), **(args | changes))

    def test_changed_files_are_not_accepted_or_reopened_after_admission(self):
        for name, before, after in [('parent', b'unchanged', b'replaced'), ('config', b'exact', b'other'),
                                    ('split', b'unrelated', b'private question'), ('samples', b'sensitive', b'other')]:
            path = self.root/(name + '.json')
            original = path.read_bytes()
            path.write_bytes(original.replace(before, after))
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.admit(TrialInputs.load(self.root))
            path.write_bytes(original)
        use = self.admit(self.inputs)
        (self.root/'parent.json').write_bytes(b'{"unrelated":"changed"}')
        self.assertEqual(json.loads(self.inputs.artifacts()['candidate']),
                         {'unrelated': 'unchanged', 'private question': 'sensitive'})
        with self.assertRaisesRegex(ValueError, 'differ from registration'):
            self.read(use['execution_event_hash'], inputs=TrialInputs.load(self.root))

    def test_signed_substitution_of_approved_text_is_rejected(self):
        for original in (b'private question', b'sensitive'):
            changed = replace(self.inputs, samples=self.inputs.samples.replace(original, b'other'))
            with self.assertRaisesRegex(ValueError, 'reviewed content'):
                self.admit(changed, envelope=self.issue(changed, self.initial))
        with self.assertRaises(ValueError):
            replace(self.inputs, config=b'{"mode":"exact-correction","mode":"exact-correction"}').unpack()
        with EventLedger.open(self.ledger.path) as db:
            self.assertEqual(db.verify()['head_hash'], self.initial)

    def test_digest_only_admission_and_mismatched_measurement_are_rejected(self):
        args = dict(envelope=self.envelope, public_key=self.key.public_key(), review=self.f.service,
                    pins=self.f.pins, dependencies=self.inputs.dependencies(), job=self.inputs.job(),
                    expected_head=self.initial)
        with self.assertRaisesRegex(ValueError, 'measured inputs'):
            self.ledger.consume(**args)
        other = replace(self.inputs, parent=b'{"unrelated":"changed"}')
        with self.assertRaisesRegex(ValueError, 'measured inputs'):
            self.ledger.consume(**args, trial_inputs=other)
        with self.assertRaisesRegex(ValueError, 'immutable'):
            replace(self.inputs, parent=bytearray(self.inputs.parent))
        self.admit(self.inputs)

    def test_wrong_outputs_and_receipts_never_close_a_trial(self):
        use = self.admit(self.inputs)
        head = use['execution_event_hash']
        artifacts = self.inputs.artifacts()
        body = permit.build_outcome(use, **self.inputs.observed(artifacts))
        signed = permit.sign_outcome(body, self.outcome)
        for name in artifacts:
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'differ from replay'):
                self.read(head, incoming=signed, artifacts=artifacts | {name: b'changed'})
        for field in ('execution_event_hash', 'actual_source_set_sha256', 'permit_sha256', 'candidate_sha256'):
            other = permit.sign_outcome(body | {field: digest(b'other')}, self.outcome)
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.read(head, incoming=other, artifacts=artifacts)
        self.assertEqual(self.read(head)['status'], 'pending')
        with self.assertRaisesRegex(ValueError, 'already registered'):
            self.admit(self.inputs, expected_head=head, envelope=self.issue(self.inputs, head))

    def test_competing_terminal_receipts_and_repeated_lookup(self):
        use = self.admit(self.inputs)
        head = use['execution_event_hash']
        artifacts = self.inputs.artifacts()
        body = permit.build_outcome(use, **self.inputs.observed(artifacts))
        barrier = Barrier(2)

        def submit(signed):
            barrier.wait(timeout=10)
            try:
                return self.read(head, incoming=signed, artifacts=artifacts)
            except (RuntimeError, ValueError) as exc:
                if 'Another process' not in str(exc) and 'head mismatch' not in str(exc):
                    raise
                return None

        signed = [permit.sign_outcome(body, self.outcome) for _ in range(2)]
        with ThreadPoolExecutor(2) as pool:
            results = list(pool.map(submit, signed))
        self.assertEqual(results.count(None), 1)
        lost = results.index(None)
        result = results[1-lost]
        self.assertEqual(self.read(result['head'], incoming=signed[1-lost], artifacts=artifacts), result)
        with self.assertRaisesRegex(ValueError, 'conflicting'):
            self.read(result['head'], incoming=signed[lost], artifacts=artifacts)
        with self.assertRaisesRegex(ValueError, 'head mismatch'):
            self.read(head)
        with self.assertRaises(ValueError):
            self.read(result['head'], artifacts=artifacts, outcome_key=self.key.public_key())

    def crash(self, phase, expected_code):
        ctx = multiprocessing.get_context('spawn')
        reader, writer = ctx.Pipe(duplex=False)
        process = ctx.Process(target=interrupt, args=(self.root, self.f.pins, self.initial, self.envelope,
                              raw(self.f.owner), raw(self.key), phase, writer))
        process.start()
        writer.close()
        self.addCleanup(reader.close)
        process.join(45)
        if process.is_alive():
            process.terminate()
            process.join(10)
            self.fail('trial child timed out')
        self.assertEqual(process.exitcode, expected_code)
        head, key = reader.recv()
        options = dict(outcome_key=Ed25519PublicKey.from_public_bytes(key), inputs=TrialInputs.load(self.root))
        if phase == 'committed':
            head = reader.recv()
        else:
            self.assertEqual(self.read(head, **options)['status'], 'pending')
        with self.assertRaises(ValueError):
            self.admit(self.inputs)
        if phase == 'registered':
            self.assertFalse((self.root/'candidate').exists())
            self.assertEqual(self.read(head, **options)['status'], 'pending')
        else:
            options['artifacts'] = {name: (self.root/name).read_bytes() for name in self.inputs.artifacts()}
            if phase == 'written':
                receipt = json.loads((self.root/'receipt.json').read_bytes())
                head = self.read(head, incoming=receipt, **options)['head']
            for _ in range(2):
                self.assertEqual(self.read(head, **options)['status'], 'completed')
        with EventLedger.open(self.ledger.path) as db:
            events = db.events()
            self.assertEqual(db.verify()['head_hash'], head)
            self.assertEqual(sum(e['kind'] == permit.USE_EVENT for e in events), 1)
            self.assertEqual(len(events), 2 if phase == 'registered' else 3)
            for text in ('private question', 'sensitive', 'unchanged'):
                self.assertNotIn(text, canonical(events))

    def test_crash_after_registration(self):
        self.crash('registered', 41)

    def test_crash_after_artifacts_before_terminal_receipt(self):
        self.crash('written', 42)

    def test_crash_after_terminal_commit(self):
        self.crash('committed', 43)
