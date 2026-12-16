from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from multiprocessing import get_context
from pathlib import Path
from shutil import copyfile
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from scripts import research_spora_anchor_custody as custody
from scripts.verify_spora_generation_trace import verify
from spora.event_ledger import canonical, digest
from spora.generation_trace import GenerationTrace
from spora.research_root_trust import root_policy_digest
from spora.trace_anchor import create_anchor
from spora.trace_witness import WitnessAuthority
from tests.test_spora_generation_trace import Tokenizer
from tests.test_spora_trace_anchor_rotation import policy


MOMENT = '2026-12-16T00:00:00Z'


def submit(db, prior, ledger, bundle, witness, barrier=None, previous_ledger_events=None):
    check = custody.check

    def synchronize(*args, **kwargs):
        result = check(*args, **kwargs)
        if barrier is not None:
            barrier.wait(timeout=60)
        return result

    with patch.object(custody, 'check', synchronize):
        return custody.accept(db, prior, ledger, bundle, tokenizer=Tokenizer(),
                              witness_public_key=witness, at_utc=MOMENT,
                              previous_ledger_events=previous_ledger_events)


class AnchorCustodyTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.db = root / 'pins #1.sqlite3'
        self.ledger = root / 'trace.sqlite3'
        self.witness = root / 'witness.json'
        key = Ed25519PrivateKey.generate()
        raw = key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
        self.witness.write_text(json.dumps(dict(public_key=raw.hex(), fingerprint=digest(raw))),
                                encoding='utf-8')
        trace = GenerationTrace(self.ledger, Tokenizer(), [1], native=True, count=1, streamed=False,
                                context=dict(base_sha256=digest(b'model'), options={}),
                                witness=WitnessAuthority(key))
        trace.finish([[1, 3, 2, 4, 0]])
        trace.commit(0)
        self.authority = trace.witness
        self.payload = verify(self.ledger, Tokenizer(), witness_public_key=self.witness)['anchor_payload']
        self.checkpoint = digest(canonical(self.payload).encode())
        self.old = Ed25519PrivateKey.generate()
        self.first = policy(1, self.old, self.payload)
        self.initial = self.pin(self.first)
        custody.provision(self.db, self.initial)
        self.request, self.second, self.new = self.rotation('second', self.first, self.old)

    def pin(self, doc):
        return custody.Pin(doc['version'], root_policy_digest(doc), self.checkpoint)

    def rotation(self, name, prior, key):
        new_key = Ed25519PrivateKey.generate()
        successor = policy(prior['version'] + 1, new_key, self.payload, prior, key)
        bundle = self.db.with_name(name + '.json')
        document = dict(previous=prior, successor=successor, old_anchor=create_anchor(self.payload, key),
                        new_anchor=create_anchor(self.payload, new_key))
        bundle.write_text(json.dumps(document), encoding='utf-8')
        return (self.db, self.pin(prior), self.ledger, bundle, self.witness), successor, new_key

    def test_lost_response_retry_and_stale_replay(self):
        with ProcessPoolExecutor(max_workers=1, mp_context=get_context('spawn')) as pool:
            pool.submit(submit, *self.request).result(timeout=90)
        receipt = submit(*self.request)
        self.assertEqual(receipt, self.pin(self.second))
        custody.confirm(self.db, receipt)
        request, third, _ = self.rotation('third', self.second, self.new)
        self.assertEqual(submit(*request), self.pin(third))
        with self.assertRaisesRegex(ValueError, 'Stale'):
            submit(*self.request)
        custody.confirm(self.db, self.pin(third))

    def test_two_verified_handoffs_race(self):
        other, alternate, _ = self.rotation('alternate', self.first, self.old)
        ctx = get_context('spawn')
        requests = [self.request, other]
        with ctx.Manager() as manager, ProcessPoolExecutor(max_workers=2, mp_context=ctx) as pool:
            barrier = manager.Barrier(2)
            jobs = [pool.submit(submit, *request, barrier) for request in requests]
            errors = [job.exception(timeout=90) for job in jobs]
        self.assertEqual(errors.count(None), 1, errors)
        winner = errors.index(None)
        self.assertIsInstance(errors[1 - winner], ValueError)
        self.assertIn('competing', str(errors[1 - winner]))
        expected = self.pin([self.second, alternate][winner])
        self.assertEqual(jobs[winner].result(), expected)
        self.assertEqual(submit(*requests[winner]), expected)
        custody.confirm(self.db, expected)

    def test_restore_requires_external_receipt(self):
        backup = self.db.with_name('earlier.sqlite3')
        copyfile(self.db, backup)
        latest = submit(*self.request)
        for stale in (self.initial, replace(latest, policy_sha256='a' * 64),
                      replace(latest, checkpoint_sha256='b' * 64)):
            with self.assertRaisesRegex(ValueError, 'external pin'):
                custody.confirm(self.db, stale)
        copyfile(backup, self.db)
        with self.assertRaisesRegex(ValueError, 'external pin'):
            custody.confirm(self.db, latest)
        # Rolling back both copies together is indistinguishable from the original state.
        custody.confirm(self.db, self.initial)

    def test_no_implicit_bootstrap(self):
        with self.assertRaises(FileExistsError):
            custody.provision(self.db, self.pin(self.second))
        missing = self.db.with_name('missing.sqlite3')
        with self.assertRaises(sqlite3.OperationalError):
            submit(missing, *self.request[1:])
        self.assertFalse(missing.exists())
        custody.confirm(self.db, self.initial)

    def test_retry_revalidates_signatures_and_version(self):
        with self.assertRaisesRegex(ValueError, 'External version'):
            submit(self.db, replace(self.initial, version=2), *self.request[2:])
        custody.confirm(self.db, self.initial)
        accepted = submit(*self.request)
        bundle = self.request[3]
        document = json.loads(bundle.read_bytes())
        document['successor']['signatures'] = {}
        bundle.write_text(json.dumps(document), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'insufficient'):
            submit(*self.request)
        custody.confirm(self.db, accepted)

    def start(self, ledger, authority):
        return GenerationTrace(ledger, Tokenizer(), [1], native=True, count=1, streamed=False,
                               context=dict(base_sha256=digest(b'model'), options={}), witness=authority)

    def append(self, ledger, authority, token=4):
        trace = self.start(ledger, authority)
        trace.finish([[1, 3, 2, token, 0]])
        trace.commit(0)
        return trace.witness

    def growth(self, ledger, prior=None):
        pin, previous, key, old_payload = prior or (self.initial, self.first, self.old, self.payload)
        payload = verify(ledger, Tokenizer(), witness_public_key=self.witness)['anchor_payload']
        new_key = Ed25519PrivateKey.generate()
        successor = policy(pin.version + 1, new_key, payload, previous, key)
        bundle = ledger.with_suffix(f'.{pin.version + 1}.json')
        bundle.write_text(json.dumps(dict(
            previous=previous, successor=successor,
            old_anchor=create_anchor(old_payload, key),
            new_anchor=create_anchor(payload, new_key))), encoding='utf-8')
        expected = custody.Pin(pin.version + 1, root_policy_digest(successor), digest(canonical(payload).encode()))
        self.latest = (expected, successor, new_key, payload)
        return (self.db, pin, ledger, bundle, self.witness), expected

    def test_stream_boundary_changes_only_the_ledger_count(self):
        trace = GenerationTrace(self.ledger, Tokenizer(), [1], native=True, count=1, streamed=True,
                                context=dict(base_sha256=digest(b'model'), options={}), witness=self.authority)
        trace.put(torch.tensor([[1]]))
        for token in [3, 2, 4, 0]:
            trace.put(torch.tensor([token]))
        trace.end()
        trace.finish([[1, 3, 2, 4, 0]])
        trace.commit(0)
        request, second = self.growth(self.ledger)
        self.assertEqual(submit(*request, previous_ledger_events=2), second)
        payload = self.latest[-1]
        self.assertEqual((payload['ledger_events'], payload['witness_events']), (5, 4))
        self.append(self.ledger, trace.witness)
        request, third = self.growth(self.ledger, self.latest)
        with self.assertRaisesRegex(ValueError, 'unfinished'):
            submit(*request, previous_ledger_events=4)
        custody.confirm(self.db, second)
        self.assertEqual(submit(*request, previous_ledger_events=5), third)
        custody.confirm(self.db, third)

    def test_append_between_reads_rejected(self):
        authority = self.append(self.ledger, self.authority)
        request, _ = self.growth(self.ledger)

        def concurrent_append(*args, **kwargs):
            report = verify(*args, **kwargs)
            self.append(self.ledger, authority)
            return report

        with patch('scripts.verify_spora_anchor_handoff.verify', concurrent_append):
            with self.assertRaisesRegex(ValueError, 'Ledger changed'):
                submit(*request, previous_ledger_events=2)
        custody.confirm(self.db, self.initial)

    def test_growth_retry_restart_and_rollback(self):
        backup = self.db.with_name('original.sqlite3')
        copyfile(self.db, backup)
        self.append(self.ledger, self.authority)
        request, expected = self.growth(self.ledger)
        for size, error in ((None, 'Unexpected checkpoint'), (1, 'unfinished'),
                            (True, 'shorter'), (4, 'shorter'), (6, 'shorter')):
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, error):
                submit(*request, previous_ledger_events=size)
        custody.confirm(self.db, self.initial)
        with ProcessPoolExecutor(max_workers=1, mp_context=get_context('spawn')) as pool:
            self.assertEqual(pool.submit(submit, *request, previous_ledger_events=2).result(90), expected)
        self.assertEqual(submit(*request, previous_ledger_events=2), expected)
        custody.confirm(self.db, expected)
        copyfile(backup, self.db)
        with self.assertRaisesRegex(ValueError, 'external pin'):
            custody.confirm(self.db, expected)

    def test_valid_signed_replacement_of_history(self):
        other = self.db.with_name('fork.sqlite3')
        first = self.append(other, WitnessAuthority(self.authority.private_key), token=3)
        self.append(other, first)
        request, _ = self.growth(other)
        with self.assertRaisesRegex(ValueError, 'Previous policy is not bound'):
            submit(*request, previous_ledger_events=2)
        custody.confirm(self.db, self.initial)

    def test_missing_turn_despite_contiguous_event_numbers(self):
        self.append(self.ledger, replace(self.authority, next_turn=3))
        request, _ = self.growth(self.ledger)
        with self.assertRaisesRegex(ValueError, 'Nonconsecutive witness turns'):
            submit(*request, previous_ledger_events=2)
        custody.confirm(self.db, self.initial)

    def test_interruption_abandonment_and_continuation(self):
        interrupted = self.start(self.ledger, self.authority)
        with self.assertRaisesRegex(ValueError, 'Unfinished generation'):
            submit(*self.request, previous_ledger_events=2)
        custody.confirm(self.db, self.initial)
        interrupted.abandon('interrupted')
        self.append(self.ledger, interrupted.witness)
        request, expected = self.growth(self.ledger)
        self.assertEqual(submit(*request, previous_ledger_events=2), expected)
        custody.confirm(self.db, expected)

    def test_two_verified_extensions_race(self):
        other = self.db.with_name('alternate.sqlite3')
        copyfile(self.ledger, other)
        self.append(self.ledger, self.authority)
        self.append(other, self.authority, token=3)
        requests, pins = zip(self.growth(self.ledger), self.growth(other))
        self.assertNotEqual(pins[0].checkpoint_sha256, pins[1].checkpoint_sha256)
        ctx = get_context('spawn')
        with ctx.Manager() as manager, ProcessPoolExecutor(max_workers=2, mp_context=ctx) as pool:
            barrier = manager.Barrier(2)
            jobs = [pool.submit(submit, *request, barrier, 2) for request in requests]
            errors = [job.exception(timeout=90) for job in jobs]
        self.assertEqual(errors.count(None), 1, errors)
        winner = errors.index(None)
        self.assertIn('competing', str(errors[1-winner]))
        self.assertEqual(jobs[winner].result(), pins[winner])
        custody.confirm(self.db, pins[winner])
