import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from spora.research_learned_revision_state import LearnedRevisionState
from spora.research_revision_spans import RevisionSpan
from spora.research_revision_state import RevisionState
from spora.research_signer_registry import SignerRegistry
from spora.research_source_receipt import (
    create_ed25519_receipt, load_or_create_ed25519_keypair,
)


class SignerRegistryTests(unittest.TestCase):
    def test_registry_rotation_and_revocation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            first_private, first_public = load_or_create_ed25519_keypair(
                root / 'first-private.pem', root / 'first-public.pem',
            )
            second_private, second_public = load_or_create_ed25519_keypair(
                root / 'second-private.pem', root / 'second-public.pem',
            )
            registry = SignerRegistry(root / 'signers.json')
            registry.register('tool-a', first_public, source_kinds={'tool_receipt'})
            text = '苏瑶负责签到。'
            first_receipt = create_ed25519_receipt(
                text, source_kind='tool_receipt',
                private_key=first_private, signer_id='tool-a',
            )
            self.assertTrue(registry.verify(
                first_receipt, text, expected_source_kind='tool_receipt',
            ))
            self.assertFalse(registry.verify(
                first_receipt, text, expected_source_kind='web',
            ))
            registry.rotate('tool-a', second_public, source_kinds={'tool_receipt'})
            self.assertFalse(registry.verify(
                first_receipt, text, expected_source_kind='tool_receipt',
            ))
            second_receipt = create_ed25519_receipt(
                text, source_kind='tool_receipt',
                private_key=second_private, signer_id='tool-a',
            )
            self.assertTrue(registry.verify(
                second_receipt, text, expected_source_kind='tool_receipt',
            ))
            registry.revoke('tool-a', reason='test')
            self.assertFalse(registry.verify(
                second_receipt, text, expected_source_kind='tool_receipt',
            ))
            entries = registry.load()['signers']['tool-a']
            self.assertEqual([entry['status'] for entry in entries], ['retired', 'revoked'])

    def test_registered_signer_receipt_enters_candidate_queue(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            private_key, public_key = load_or_create_ed25519_keypair(
                root / 'private.pem', root / 'public.pem',
            )
            registry = SignerRegistry(root / 'signers.json')
            registry.register('tool-a', public_key, source_kinds={'tool_receipt'})
            text = '苏瑶负责签到。'
            receipt = create_ed25519_receipt(
                text, source_kind='tool_receipt',
                private_key=private_key, signer_id='tool-a',
            )
            learned = LearnedRevisionState(
                RevisionState(), None, None, None,
                state_path=root / 'state.json', head_sha256='a' * 64,
            )
            learned.observe_source(text, [
                RevisionSpan('person', 0, 2),
                RevisionSpan('trigger', 2, 4),
                RevisionSpan('task', 4, 6),
            ], source_kind='tool_receipt', receipt=receipt, signer_registry=registry)
            self.assertEqual(len(learned.state.pending), 1)
            self.assertEqual(
                learned.state.pending[0]['source_receipt']['signer_id'],
                'tool-a',
            )


if __name__ == '__main__':
    unittest.main()
