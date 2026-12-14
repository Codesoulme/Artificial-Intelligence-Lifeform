from pathlib import Path
import tempfile
import unittest

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from spora.event_ledger import EventLedger
from spora.generation_trace import GenerationTrace
from spora.trace_witness import WitnessAuthority, verify_chain
from tests.test_spora_generation_trace import Tokenizer


class GenerationTraceWitnessTests(unittest.TestCase):
    def test_generation_events_carry_external_start_and_finish_witnesses(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'trace.sqlite3'
            private = Ed25519PrivateKey.generate()
            authority = WitnessAuthority(private)
            trace = GenerationTrace(
                path, Tokenizer(), [1], native=True, count=1, streamed=False,
                context={'base_sha256': 'model', 'options': {'temperature': None}},
                witness=authority)
            trace.finish([[1, 3, 2, 4, 0]])
            receipt = trace.commit(0)
            with EventLedger.open(path) as ledger:
                events = ledger.events()
            witnesses = [event['payload']['witness'] for event in events if event['payload'].get('witness')]
            self.assertEqual(verify_chain(witnesses, private.public_key())['turns'], 1)
            self.assertEqual(receipt['witness'], witnesses[-1])

