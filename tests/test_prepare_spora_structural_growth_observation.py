import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.prepare_spora_structural_growth_observation import build_observation
from spora.growth_evaluation import file_sha256


class PrepareStructuralGrowthObservationTests(unittest.TestCase):
    def test_candidate_bundle_binds_journal_and_shared_selector(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / 'checkpoint.pt'
            candidate = root / 'candidate.pt'
            journal = root / 'candidate.pt.journal.jsonl'
            selector = root / 'selector.pt'
            result_path = root / 'result.json'
            audit_path = root / 'growth-audit.json'
            checkpoint.write_bytes(b'same structural weights')
            candidate.write_bytes(checkpoint.read_bytes())
            journal.write_bytes(b'candidate memory events')
            selector.write_bytes(b'shared address selector')
            audit_path.write_bytes(b'audit manifest')
            result_path.write_text(json.dumps({
                'format': 'test-result',
                'profile': str(candidate),
                'source_checkpoint': str(checkpoint),
                'status': {'journal': str(journal)},
                'checks': {},
            }), encoding='utf-8')

            observation = build_observation(
                result_path,
                audit_path,
                selector=selector,
            )

            self.assertEqual(
                observation['candidate']['sha256'],
                observation['parent']['sha256'],
            )
            self.assertEqual(
                [row['name'] for row in observation['candidate']['components']],
                ['structural_selector', 'structural_journal'],
            )
            self.assertEqual(
                [row['name'] for row in observation['parent']['components']],
                ['structural_selector'],
            )
            self.assertEqual(
                observation['candidate']['components'][1]['sha256'],
                file_sha256(journal),
            )

    def test_parent_bundle_can_bind_existing_memory_journal(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / 'checkpoint.pt'
            candidate = root / 'candidate.pt'
            parent_journal = root / 'parent.journal.jsonl'
            candidate_journal = root / 'candidate.journal.jsonl'
            selector = root / 'selector.pt'
            result_path = root / 'result.json'
            audit_path = root / 'growth-audit.json'
            checkpoint.write_bytes(b'unchanged weights')
            candidate.write_bytes(checkpoint.read_bytes())
            parent_journal.write_bytes(b'parent experiences')
            candidate_journal.write_bytes(b'parent experiences plus update')
            selector.write_bytes(b'shared selector')
            audit_path.write_bytes(b'audit manifest')
            result_path.write_text(json.dumps({
                'format': 'test-result',
                'profile': str(candidate),
                'source_checkpoint': str(checkpoint),
                'status': {'journal': str(candidate_journal)},
                'checks': {},
            }), encoding='utf-8')

            observation = build_observation(
                result_path,
                audit_path,
                selector=selector,
                candidate_journal=candidate_journal,
                parent_journal=parent_journal,
            )

            self.assertEqual(
                [row['name'] for row in observation['parent']['components']],
                ['structural_selector', 'structural_journal'],
            )
            self.assertEqual(
                observation['parent']['components'][1]['sha256'],
                file_sha256(parent_journal),
            )
            self.assertNotEqual(
                observation['parent']['components'][1]['sha256'],
                observation['candidate']['components'][1]['sha256'],
            )


if __name__ == '__main__':
    unittest.main()
