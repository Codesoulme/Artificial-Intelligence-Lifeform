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


def submit(db, prior, ledger, bundle, witness, barrier=None):
    check = custody.check

    def synchronize(*args, **kwargs):
        result = check(*args, **kwargs)
        if barrier is not None:
            barrier.wait(timeout=60)
        return result

    with patch.object(custody, 'check', synchronize):
        return custody.accept(db, prior, ledger, bundle, tokenizer=Tokenizer(),
                              witness_public_key=witness, at_utc=MOMENT)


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
