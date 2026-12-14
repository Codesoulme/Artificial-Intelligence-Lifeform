import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

import torch
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from spora.event_ledger import EventLedger
from spora.generation_trace import GenerationTrace
from spora.runtime_binding import create_binding, save_binding
from spora.trace_witness import WitnessAuthority, digest
from tests.test_spora_generation_trace import Tokenizer
from scripts.pin_spora_trace_head import run as pin
from scripts.verify_spora_generation_trace import verify


class GenerationTraceWitnessVerifierTests(unittest.TestCase):
    def test_snapshot_requires_and_checks_the_pinned_public_key(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            private = Ed25519PrivateKey.generate()
            trace = GenerationTrace(
                root/'trace.sqlite3', Tokenizer(), [1], native=True, count=1, streamed=False,
                context={'base_sha256': digest('model'), 'options': {}},
                witness=WitnessAuthority(private))
            trace.finish([[1, 3, 2, 4, 0]])
            trace.commit(0)
            public = private.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex()
            public_path = root/'public.json'
            public_path.write_text(json.dumps({
                'public_key': public,
                'fingerprint': digest(bytes.fromhex(public)),
            }), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'required'):
                verify(root/'trace.sqlite3', Tokenizer())
            self.assertEqual(
                verify(root/'trace.sqlite3', Tokenizer(), witness_public_key=public_path)['snapshot']['events'],
                2,
            )

    def test_abandoned_generation_is_closed_without_becoming_an_answer(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            private = Ed25519PrivateKey.generate()
            trace = GenerationTrace(
                root/'trace.sqlite3', Tokenizer(), [1], native=True, count=1, streamed=True,
                context={'base_sha256': digest('model'), 'options': {}},
                witness=WitnessAuthority(private))
            trace.put(torch.tensor([[1]]))
            trace.put(torch.tensor([3]))
            trace.abandon('process interrupted')
            public = private.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex()
            public_path = root/'public.json'
            public_path.write_text(json.dumps({
                'public_key': public,
                'fingerprint': digest(bytes.fromhex(public)),
            }), encoding='utf-8')
            report = verify(root/'trace.sqlite3', Tokenizer(), witness_public_key=public_path)
            self.assertEqual(report['turns'][0]['status'], 'abandoned')
            self.assertEqual(report['snapshot']['events'], 2)

    def test_witnessed_ledger_rejects_an_unwitnessed_generation_prefix(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'trace.sqlite3'
            tokenizer = Tokenizer()
            first = GenerationTrace(
                path, tokenizer, [1], native=True, count=1, streamed=False,
                context={'base_sha256': digest('model'), 'options': {}})
            first.finish([[1, 3, 2, 4, 0]])
            first.commit(0)
            private = Ed25519PrivateKey.generate()
            second = GenerationTrace(
                path, tokenizer, [1], native=True, count=1, streamed=False,
                context={'base_sha256': digest('model'), 'options': {}},
                witness=WitnessAuthority(private))
            second.finish([[1, 3, 2, 4, 0]])
            second.commit(0)
            public = private.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex()
            public_path = root / 'public.json'
            public_path.write_text(json.dumps({
                'public_key': public,
                'fingerprint': digest(bytes.fromhex(public)),
            }), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Unwitnessed generation'):
                verify(path, tokenizer, witness_public_key=public_path)

    def test_runtime_binding_is_required_when_requested(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            private = Ed25519PrivateKey.generate()
            component = root/'component.bin'
            component.write_bytes(b'component')
            binding = create_binding(root, {'component': component})
            binding_path = root/'runtime-binding.json'
            binding_sha256 = save_binding(binding_path, binding)
            trace = GenerationTrace(
                root/'trace.sqlite3', Tokenizer(), [1], native=True, count=1, streamed=False,
                context={
                    'base_sha256': digest('model'),
                    'options': {},
                    'runtime_binding_sha256': binding_sha256,
                },
                witness=WitnessAuthority(private))
            trace.finish([[1, 3, 2, 4, 0]])
            trace.commit(0)
            public = private.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex()
            public_path = root/'public.json'
            public_path.write_text(json.dumps({
                'public_key': public,
                'fingerprint': digest(bytes.fromhex(public)),
            }), encoding='utf-8')
            report = verify(
                root/'trace.sqlite3', Tokenizer(),
                witness_public_key=public_path,
                runtime_binding=binding_path,
                runtime_root=root,
            )
            self.assertEqual(report['snapshot']['events'], 2)
            component.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'file changed'):
                verify(
                    root/'trace.sqlite3', Tokenizer(),
                    witness_public_key=public_path,
                    runtime_binding=binding_path,
                    runtime_root=root,
                )

    def test_independent_anchor_rejects_a_valid_old_ledger(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ledger_path = root/'trace.sqlite3'
            old_path = root/'old.sqlite3'
            tokenizer = Tokenizer()
            private = Ed25519PrivateKey.generate()
            trace = GenerationTrace(
                ledger_path, tokenizer, [1], native=True, count=1, streamed=False,
                context={'base_sha256': digest('model'), 'options': {}},
                witness=WitnessAuthority(private))
            trace.finish([[1, 3, 2, 4, 0]])
            trace.commit(0)
            with EventLedger.open(ledger_path) as ledger:
                old = sqlite3.connect(old_path)
                try:
                    ledger.connection.backup(old)
                finally:
                    old.close()
            second = GenerationTrace(
                ledger_path, tokenizer, [1], native=True, count=1, streamed=False,
                context={'base_sha256': digest('model'), 'options': {}}, witness=trace.witness)
            second.finish([[1, 3, 2, 4, 0]])
            second.commit(0)
            witness_public = private.public_key()
            public_path = root/'public.json'
            public_path.write_text(json.dumps({
                'public_key': witness_public.public_bytes(Encoding.Raw, PublicFormat.Raw).hex(),
                'fingerprint': digest(witness_public.public_bytes(Encoding.Raw, PublicFormat.Raw)),
            }), encoding='utf-8')
            anchor_public_path = root/'anchor-public.pem'
            anchor_path = root/'anchor.json'
            pin_args = (ledger_path, public_path, root/'anchor-private.pem',
                        anchor_public_path, anchor_path)
            pin(*pin_args, tokenizer=tokenizer)
            with self.assertRaises(FileExistsError):
                pin(*pin_args, tokenizer=tokenizer)
            self.assertEqual(verify(old_path, tokenizer, witness_public_key=public_path)['events'], 2)
            keys = dict(witness_public_key=public_path, trace_anchor=anchor_path,
                        anchor_public_key=anchor_public_path)
            self.assertEqual(verify(ledger_path, tokenizer, **keys)['events'], 4)
            with self.assertRaisesRegex(ValueError, 'does not match'):
                verify(old_path, tokenizer, **keys)

            wrong_key = root/'wrong-anchor.pem'
            wrong_key.write_bytes(witness_public.public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo))
            with self.assertRaisesRegex(ValueError, 'require different keys'):
                verify(ledger_path, tokenizer, **dict(keys, anchor_public_key=wrong_key))
            wrong_key.write_bytes(Ed25519PrivateKey.generate().public_key().public_bytes(
                Encoding.PEM, PublicFormat.SubjectPublicKeyInfo))
            with self.assertRaisesRegex(ValueError, 'Invalid trace anchor signature'):
                verify(ledger_path, tokenizer, **dict(keys, anchor_public_key=wrong_key))
