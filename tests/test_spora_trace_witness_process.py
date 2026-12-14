import unittest
from pathlib import Path
import sys
import tempfile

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

    def test_external_process_resumes_a_pinned_chain(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            command = [sys.executable, str(Path('scripts/spora_trace_witness_authority.py').resolve()),
                       '--state', str(root / 'state.json'), '--private-key', str(root / 'private.pem'),
                       '--public-key', str(root / 'public.pem')]
            first = SubprocessWitness(command)
            start, first = first.start(
                input_sha256=digest('one'), model_sha256=digest('model'),
                configuration_sha256=digest('config'), context_sha256=digest('context'),
                candidate_count=1, native=True, streamed=True)
            public_key = first.public_key
            first.close()
            second = SubprocessWitness(command)
            self.addCleanup(second.close)
            finish, second = second.finish(
                start, output_sha256=digest('output'), selected=0, candidate_count=1)
            next_start, second = second.start(
                input_sha256=digest('two'), model_sha256=digest('model'),
                configuration_sha256=digest('config'), context_sha256=digest('context'),
                candidate_count=1, native=True, streamed=True)
            second_finish, second = second.finish(
                next_start, output_sha256=digest('output-two'), selected=0, candidate_count=1)
            self.assertEqual(verify_chain([start, finish, next_start, second_finish], public_key)['turns'], 2)

    def test_external_process_can_abandon_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            command = [sys.executable, str(Path('scripts/spora_trace_witness_authority.py').resolve()),
                       '--state', str(root / 'state.json'), '--private-key', str(root / 'private.pem'),
                       '--public-key', str(root / 'public.pem')]
            first = SubprocessWitness(command)
            start, first = first.start(
                input_sha256=digest('one'), model_sha256=digest('model'),
                configuration_sha256=digest('config'), context_sha256=digest('context'),
                candidate_count=1, native=True, streamed=True)
            abandoned, first = first.abandon(start, reason_sha256=digest('stopped'))
            public_key = first.public_key
            first.close()
            second = SubprocessWitness(command)
            self.addCleanup(second.close)
            next_start, second = second.start(
                input_sha256=digest('two'), model_sha256=digest('model'),
                configuration_sha256=digest('config'), context_sha256=digest('context'),
                candidate_count=1, native=True, streamed=True)
            next_finish, second = second.finish(
                next_start, output_sha256=digest('output'), selected=0, candidate_count=1)
            self.assertEqual(verify_chain([start, abandoned, next_start, next_finish], public_key)['turns'], 2)

    def test_persisted_open_turn_can_be_recovered_after_process_loss(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            command = [sys.executable, str(Path('scripts/spora_trace_witness_authority.py').resolve()),
                       '--state', str(root / 'state.json'), '--private-key', str(root / 'private.pem'),
                       '--public-key', str(root / 'public.pem')]
            first = SubprocessWitness(command)
            start, first = first.start(
                input_sha256=digest('one'), model_sha256=digest('model'),
                configuration_sha256=digest('config'), context_sha256=digest('context'),
                candidate_count=1, native=True, streamed=True)
            public_key = first.public_key
            first.close()
            second = SubprocessWitness(command)
            self.addCleanup(second.close)
            abandoned, second = second.recover(reason_sha256=digest('process_lost'))
            next_start, second = second.start(
                input_sha256=digest('two'), model_sha256=digest('model'),
                configuration_sha256=digest('config'), context_sha256=digest('context'),
                candidate_count=1, native=True, streamed=True)
            next_finish, second = second.finish(
                next_start, output_sha256=digest('output'), selected=0, candidate_count=1)
            self.assertEqual(verify_chain([start, abandoned, next_start, next_finish], public_key)['turns'], 2)

