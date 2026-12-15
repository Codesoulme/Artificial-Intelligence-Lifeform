from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from spora.research_root_trust import create_root_policy, root_policy_digest
from spora.event_ledger import canonical
from spora.research_trace_anchor_rotation import anchor_role, verify_handoff, verify_report_handoff
from spora.trace_anchor import create_anchor, make_payload


def check_in_worker(path, bundle, public_path, pins):
    from scripts.verify_spora_anchor_handoff import check
    from tests.test_spora_generation_trace import Tokenizer

    return check(path, bundle, tokenizer=Tokenizer(), witness_public_key=public_path, **pins)


def policy(version, key, payload, prior=None, old_key=None):
    name = anchor_role(version, payload)
    signers = {name: key}
    if old_key:
        signers[next(iter(prior['keys']))] = old_key
    return create_root_policy(
        version=version, public_keys={name: key.public_key()}, threshold=1,
        signing_private_keys=signers, previous_policy=prior,
        not_before_utc='2026-12-01T00:00:00Z', expires_at_utc='2027-01-01T00:00:00Z')


class AnchorRotationTests(unittest.TestCase):
    def setUp(self):
        self.old, self.new, self.witness = [Ed25519PrivateKey.generate() for _ in range(3)]
        self.heads = dict(ledger_snapshot=dict(events=4, head_hash='a' * 64),
                          witness_snapshot=dict(events=4, head='b' * 64),
                          witness_public_key=self.witness.public_key())
        self.payload = make_payload(**self.heads)
        self.first = policy(1, self.old, self.payload)
        self.second = policy(2, self.new, self.payload, self.first, self.old)
        self.inputs = dict(self.heads, previous=self.first, successor=self.second,
                           trusted_policy_sha256=root_policy_digest(self.first),
                           old_anchor=create_anchor(self.payload, self.old),
                           new_anchor=create_anchor(self.payload, self.new),
                           at_utc='2026-12-16T00:00:00Z')

    def test_two_handoffs_and_stale_pin(self):
        pin = verify_handoff(**dict(self.inputs, successor=json.loads(json.dumps(self.second))))
        self.assertEqual(pin, root_policy_digest(self.second))
        with self.assertRaisesRegex(ValueError, 'untrusted'):
            verify_handoff(**dict(self.inputs, trusted_policy_sha256=pin))
        third_key = Ed25519PrivateKey.generate()
        third = policy(3, third_key, self.payload, self.second, self.new)
        next_pin = verify_handoff(**dict(
            self.inputs, previous=self.second, successor=third, trusted_policy_sha256=pin,
            old_anchor=self.inputs['new_anchor'], new_anchor=create_anchor(self.payload, third_key)))
        self.assertEqual(next_pin, root_policy_digest(third))

    def test_both_signatures_required(self):
        for signer in self.second['signatures']:
            signatures = self.second['signatures'].copy()
            del signatures[signer]
            with self.subTest(signer=signer), self.assertRaisesRegex(ValueError, 'insufficient'):
                verify_handoff(**dict(self.inputs, successor=dict(self.second, signatures=signatures)))

    def test_skip_reuse_or_wrong_parent(self):
        other = policy(1, self.old, dict(self.payload, ledger_head='d' * 64))
        for candidate in (policy(3, self.new, self.payload, self.first, self.old),
                          policy(2, self.old, self.payload, self.first, self.old),
                          policy(2, self.new, self.payload, other, self.old),
                          policy(2, self.witness, self.payload, self.first, self.old)):
            with self.assertRaises(ValueError):
                verify_handoff(**dict(self.inputs, successor=candidate))

    def test_same_size_fork_even_with_two_valid_anchors(self):
        for change in (dict(ledger_snapshot=dict(events=4, head_hash='c' * 64)),
                       dict(witness_snapshot=dict(events=4, head='d' * 64)),
                       dict(witness_public_key=Ed25519PrivateKey.generate().public_key())):
            payload = make_payload(**dict(self.heads, **change))
            with self.assertRaisesRegex(ValueError, 'not bound'):
                verify_handoff(**dict(self.inputs, **change,
                                      old_anchor=create_anchor(payload, self.old),
                                      new_anchor=create_anchor(payload, self.new)))

    def test_wrong_anchor_or_time(self):
        for change in (dict(old_anchor=self.inputs['new_anchor']),
                       dict(new_anchor=self.inputs['old_anchor']),
                       dict(new_anchor=create_anchor(dict(self.payload, ledger_events=2), self.new)),
                       dict(at_utc='2027-02-01T00:00:00Z'), dict(at_utc=None)):
            with self.assertRaises(ValueError):
                verify_handoff(**dict(self.inputs, **change))

    def test_witnessed_sqlite_checkpoint_and_append(self):
        from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
        from scripts.verify_spora_generation_trace import verify
        from spora.generation_trace import GenerationTrace
        from spora.trace_witness import WitnessAuthority, digest
        from tests.test_spora_generation_trace import Tokenizer

        with TemporaryDirectory() as directory:
            path = Path(directory) / 'trace.sqlite3'
            public_path = Path(directory) / 'witness.json'
            key = self.witness.public_key()
            raw = key.public_bytes(Encoding.Raw, PublicFormat.Raw)
            public_path.write_text(json.dumps(dict(public_key=raw.hex(), fingerprint=digest(raw))),
                                   encoding='utf-8')
            authority = WitnessAuthority(self.witness)

            def append():
                nonlocal authority
                trace = GenerationTrace(
                    path, Tokenizer(), [1], native=True, count=1, streamed=False,
                    context=dict(base_sha256=digest('model'), options={}), witness=authority)
                trace.finish([[1, 3, 2, 4, 0]])
                trace.commit(0)
                authority = trace.witness
                return verify(path, Tokenizer(), witness_public_key=public_path)

            report = append()
            payload = report['anchor_payload']
            first = policy(1, self.old, payload)
            second = policy(2, self.new, payload, first, self.old)
            handoff = dict(previous=first, successor=second, witness_public_key=key,
                           trusted_policy_sha256=root_policy_digest(first),
                           trusted_checkpoint_sha256=sha256(canonical(payload).encode()).hexdigest(),
                           old_anchor=create_anchor(payload, self.old),
                           new_anchor=create_anchor(payload, self.new), at_utc=self.inputs['at_utc'])
            self.assertEqual(verify_report_handoff(report, **handoff), root_policy_digest(second))
            public = {k: handoff[k] for k in ('previous', 'successor', 'old_anchor', 'new_anchor')}
            pins = {k: handoff[k] for k in ('trusted_policy_sha256', 'trusted_checkpoint_sha256', 'at_utc')}
            bundle = path.with_name('handoff.json')
            bundle.write_text(json.dumps(public), encoding='utf-8')
            with ProcessPoolExecutor(max_workers=1, mp_context=get_context('spawn')) as pool:
                result = pool.submit(check_in_worker, path, bundle, public_path, pins).result(timeout=90)
                self.assertEqual(result['next_policy_sha256'], root_policy_digest(second))
                self.assertEqual(result['status'], 'verified_pending_external_pin')
                self.assertEqual(result['faithfulness'], 'untested')
                stale = dict(pins, trusted_policy_sha256=result['next_policy_sha256'])
                with self.assertRaisesRegex(ValueError, 'untrusted'):
                    pool.submit(check_in_worker, path, bundle, public_path, stale).result(timeout=90)
                bundle.write_text(json.dumps(dict(public, **pins)), encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'only public'):
                    pool.submit(check_in_worker, path, bundle, public_path, pins).result(timeout=90)
            with self.assertRaisesRegex(ValueError, 'Inconsistent'):
                verify_report_handoff(dict(report, events=0), **handoff)
            later = append()
            self.assertEqual((report['events'], later['events']), (2, 4))
            with self.assertRaisesRegex(ValueError, 'Unexpected checkpoint'):
                verify_report_handoff(later, **handoff)
            handoff['trusted_checkpoint_sha256'] = sha256(
                canonical(later['anchor_payload']).encode()).hexdigest()
            with self.assertRaisesRegex(ValueError, 'Unexpected checkpoint'):
                verify_report_handoff(report, **handoff)
            with self.assertRaisesRegex(ValueError, 'not bound'):
                verify_report_handoff(later, **handoff)
            authority = WitnessAuthority(self.witness)
            with self.assertRaisesRegex(ValueError, 'not contiguous'):
                append()
