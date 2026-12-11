import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from spora.research_signer_registry import SignerRegistry
from spora.research_source_receipt import load_or_create_ed25519_keypair
from spora.research_tool_memory import (
    ToolMemoryProxy, execute_tool, memory_text_from_tool,
)


class FakeLearned:
    def __init__(self):
        self.state = SimpleNamespace(pending=[])

    def observe_external_text(self, text, *, source_kind, receipt, signer_registry):
        candidate = {
            'id': 1,
            'source_kind': source_kind,
            'source_receipt': receipt,
            'text': text,
        }
        self.state.pending.append(candidate)
        return (object(), object())


class ToolMemoryTests(unittest.TestCase):
    def test_signed_tool_result_enters_candidate_queue(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            private_key, public_key = load_or_create_ed25519_keypair(
                root / 'private.pem', root / 'public.pem',
            )
            registry = SignerRegistry(root / 'signers.json')
            registry.register('tool-a', public_key, source_kinds={'tool_receipt'})
            proxy = ToolMemoryProxy(
                signer_id='tool-a', private_key=private_key, registry=registry,
            )
            learned = FakeLearned()
            result = proxy.ingest(learned, '赵晴负责签到。')
            self.assertEqual(result['candidate_ids'], [1])
            self.assertEqual(learned.state.pending[0]['source_kind'], 'tool_receipt')
            self.assertTrue(registry.verify(
                result['receipt'], '赵晴负责签到。',
                expected_source_kind='tool_receipt',
            ))

    def test_unregistered_tool_signer_is_rejected(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            private_key, _ = load_or_create_ed25519_keypair(
                root / 'private.pem', root / 'public.pem',
            )
            proxy = ToolMemoryProxy(
                signer_id='tool-a', private_key=private_key,
                registry=SignerRegistry(root / 'signers.json'),
            )
            with self.assertRaises(ValueError):
                proxy.ingest(FakeLearned(), '赵晴负责签到。')

    def test_command_execution_and_timeout_are_captured(self):
        result = execute_tool([
            sys.executable, '-c', 'print("赵晴负责签到。")',
        ], timeout=10)
        self.assertEqual(result.exit_code, 0)
        payload = json.loads(memory_text_from_tool(result))
        self.assertEqual(payload['exit_code'], 0)
        self.assertIn('赵晴负责签到。', payload['output'])

        timeout = execute_tool([
            sys.executable, '-c', 'import time; time.sleep(2)',
        ], timeout=.1)
        self.assertTrue(timeout.timed_out)
        self.assertEqual(timeout.exit_code, -1)


if __name__ == '__main__':
    unittest.main()
