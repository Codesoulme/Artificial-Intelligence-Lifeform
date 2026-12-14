import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from spora.growth_audit import (
    GrowthSource,
    build_growth_audit,
    verify_growth_manifest,
    write_growth_manifest,
)
from spora.research_revision_persistence import save_revision_state
from spora.research_revision_state import RevisionState
from spora.structural_journal import append_event, ensure_journal, load_journal
from spora.value_experience import ValueExperienceStore


def structural_event(key, value):
    return {
        'key': key,
        'value': value,
        'source': 'direct',
        'quality': 1.0,
        'valid_at': None,
        'cursor_before': 0,
        'cursor_after': 1,
        'pages_before': 0,
        'pages_after': 0,
        'action': 'new',
    }


class GrowthAuditTests(unittest.TestCase):
    def make_sources(self, root):
        revision_path = root / 'revision-state.json'
        revision = RevisionState(session_id='growth-audit')
        revision.append_ledger_event(
            'observation',
            {'fact': 'first'},
            source='user_statement',
            idempotency_key='observation-first',
        )
        save_revision_state(revision_path, revision, 'a' * 64, 0)

        checkpoint = root / 'profile.pt'
        checkpoint.write_bytes(b'checkpoint-v1')
        checkpoint_sha256 = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        journal = ensure_journal(checkpoint, checkpoint_sha256)
        loaded = load_journal(journal, checkpoint_sha256)
        append_event(
            journal,
            expected_digest=loaded['digest'],
            base_checkpoint_sha256=checkpoint_sha256,
            event=structural_event('alpha', True),
        )

        value_path = root / 'values.jsonl'
        store = ValueExperienceStore(value_path)
        store.record_experience('问题', '回答', provenance_route='runtime')
        return [
            GrowthSource('revision', 'revision_ledger', revision_path),
            GrowthSource('structural', 'structural_journal', journal, checkpoint),
            GrowthSource('value', 'value_experience', value_path),
        ]

    def test_chain_is_deterministic_and_manifest_reloads(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            sources = self.make_sources(root)
            first = build_growth_audit(sources)
            second = build_growth_audit(sources)
            self.assertEqual(first['head_hash'], second['head_hash'])
            self.assertEqual(first['events'], second['events'])
            self.assertEqual(first['ordering'], ['revision', 'structural', 'value'])
            self.assertEqual(first['summary']['event_count'], 3)
            self.assertEqual(
                first['events'][-1]['parent_hash'],
                first['events'][-2]['event_hash'],
            )
            manifest_path = root / 'growth-manifest.json'
            write_growth_manifest(manifest_path, sources)
            verified = verify_growth_manifest(manifest_path)
            self.assertTrue(verified['verified'])
            self.assertEqual(verified['head_hash'], first['head_hash'])

    def test_source_tampering_is_rejected(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            sources = self.make_sources(root)
            manifest_path = root / 'growth-manifest.json'
            write_growth_manifest(manifest_path, sources)
            value_path = root / 'values.jsonl'
            value_path.write_text(
                value_path.read_text(encoding='utf-8').replace('回答', '篡改'),
                encoding='utf-8',
            )
            with self.assertRaisesRegex(ValueError, 'does not match'):
                verify_growth_manifest(manifest_path)

    def test_value_duplicates_and_reordering_fail_closed(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'values.jsonl'
            rows = [
                {
                    'kind': 'value_experience',
                    'id': 'same',
                    'observed_at': '2026-12-14T00:00:02+00:00',
                },
                {
                    'kind': 'value_feedback',
                    'id': 'same',
                    'observed_at': '2026-12-14T00:00:01+00:00',
                },
            ]
            path.write_text(
                ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows),
                encoding='utf-8',
            )
            with self.assertRaisesRegex(ValueError, 'out of order'):
                build_growth_audit([GrowthSource('value', 'value_experience', path)])
            rows[1]['observed_at'] = '2026-12-14T00:00:03+00:00'
            path.write_text(
                ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows),
                encoding='utf-8',
            )
            with self.assertRaisesRegex(ValueError, 'Duplicate value experience event id'):
                build_growth_audit([GrowthSource('value', 'value_experience', path)])

    def test_missing_checkpoint_and_duplicate_source_are_rejected(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'values.jsonl'
            path.write_text('', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Duplicate growth source name'):
                build_growth_audit([
                    GrowthSource('same', 'value_experience', path),
                    GrowthSource('same', 'value_experience', path),
                ])
            with self.assertRaisesRegex(ValueError, 'requires its checkpoint'):
                build_growth_audit([
                    GrowthSource('structural', 'structural_journal', path),
                ])


if __name__ == '__main__':
    unittest.main()
