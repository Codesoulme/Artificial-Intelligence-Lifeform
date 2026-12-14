import unittest

from spora.trace_witness import SubprocessWitness, digest, verify_chain


class TraceWitnessProcessTests(unittest.TestCase):
    def test_external_process_owns_the_signing_key_and_keeps_order(self):
        witness = SubprocessWitness()
        self.addCleanup(witness.close)
        start, witness = witness.start(
            input_sha256=digest('question'), model_sha256=digest('model'),
            configuration_sha256=digest('config'), context_sha256=digest('context'),
            candidate_count=1, native=True, streamed=True)
        finish, witness = witness.finish(
            start, output_sha256=digest('output'), selected=0, candidate_count=1)
        self.assertEqual(verify_chain([start, finish], witness.public_key)['turns'], 1)
        self.assertTrue(witness.fingerprint)

