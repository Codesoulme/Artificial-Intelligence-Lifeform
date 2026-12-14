import unittest

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from spora.trace_witness import WitnessAuthority, digest, verify_chain


class TraceWitnessTests(unittest.TestCase):
    def setUp(self):
        self.private = Ed25519PrivateKey.generate()
        self.public = self.private.public_key()
        self.authority = WitnessAuthority(self.private)

    def issue_turn(self, authority, turn_input='question'):
        start, authority = authority.start(
            input_sha256=digest(turn_input), model_sha256=digest('model'),
            configuration_sha256=digest('config'), context_sha256=digest('context'),
            candidate_count=2, native=True, streamed=True)
        finish, authority = authority.finish(
            start, output_sha256=digest('output'), selected=1, candidate_count=2)
        return [start, finish], authority

    def test_chain_requires_start_and_finish(self):
        first, authority = self.issue_turn(self.authority)
        second, authority = self.issue_turn(authority, 'second')
        self.assertEqual(verify_chain(first + second, self.public)['turns'], 2)
        with self.assertRaisesRegex(ValueError, 'unfinished'):
            verify_chain(first[:1], self.public)

    def test_tampering_and_wrong_order_are_rejected(self):
        receipts, _ = self.issue_turn(self.authority)
        changed = [dict(row) for row in receipts]
        changed[1]['output_sha256'] = digest('different')
        with self.assertRaisesRegex(ValueError, 'signature'):
            verify_chain(changed, self.public)
        with self.assertRaisesRegex(ValueError, 'sequence'):
            verify_chain(receipts[::-1], self.public)

    def test_finish_cannot_close_another_turn(self):
        start, authority = self.authority.start(
            input_sha256=digest('one'), model_sha256=digest('model'),
            configuration_sha256=digest('config'), context_sha256=digest('context'),
            candidate_count=1, native=True, streamed=True)
        with self.assertRaisesRegex(ValueError, 'already open'):
            authority.start(
                input_sha256=digest('two'), model_sha256=digest('model'),
                configuration_sha256=digest('config'), context_sha256=digest('context'),
                candidate_count=1, native=True, streamed=True)
        finish, authority = authority.finish(
            start, output_sha256=digest('out'), selected=0, candidate_count=1)
        self.assertEqual(verify_chain([start, finish], self.public)['turns'], 1)

    def test_abandon_closes_only_the_open_turn_and_allows_continuation(self):
        start, authority = self.authority.start(
            input_sha256=digest('interrupted'), model_sha256=digest('model'),
            configuration_sha256=digest('config'), context_sha256=digest('context'),
            candidate_count=1, native=True, streamed=True)
        abandoned, authority = authority.abandon(start, reason_sha256=digest('interrupted'))
        next_start, authority = authority.start(
            input_sha256=digest('next'), model_sha256=digest('model'),
            configuration_sha256=digest('config'), context_sha256=digest('context'),
            candidate_count=1, native=True, streamed=True)
        next_finish, authority = authority.finish(
            next_start, output_sha256=digest('output'), selected=0, candidate_count=1)
        result = verify_chain([start, abandoned, next_start, next_finish], self.public)
        self.assertEqual(result['turns'], 2)
        self.assertEqual(abandoned['phase'], 'abandon')

    def test_abandon_requires_the_current_start(self):
        start, authority = self.authority.start(
            input_sha256=digest('one'), model_sha256=digest('model'),
            configuration_sha256=digest('config'), context_sha256=digest('context'),
            candidate_count=1, native=True, streamed=True)
        with self.assertRaisesRegex(ValueError, 'digest'):
            authority.abandon(start, reason_sha256='short')

