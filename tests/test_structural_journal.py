import json
from pathlib import Path
import tempfile
import unittest

from spora.durable import RevisionConflict
from spora.structural_journal import (
    EVENT_SCHEMA_VERSION,
    _digest,
    append_event,
    audit_journal,
    ensure_journal,
    event_kind,
    file_sha256,
    journal_path,
    load_journal,
    migrate_journal,
)


def event(key, value, before, after):
    return {
        'key': key,
        'value': value,
        'source': 'direct',
        'quality': 1.0,
        'valid_at': None,
        'cursor_before': before,
        'cursor_after': after,
        'pages_before': 0,
        'pages_after': 0,
        'action': 'new',
    }


class StructuralJournalTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.checkpoint = self.root / 'profile.pt'
        self.checkpoint.write_bytes(b'base')
        self.base_sha = 'a' * 64

    def tearDown(self):
        self.temporary.cleanup()

    def test_events_append_with_a_verified_chain(self):
        path = ensure_journal(self.checkpoint, self.base_sha)
        first = load_journal(path, self.base_sha)
        entry, digest = append_event(
            path,
            expected_digest=first['digest'],
            base_checkpoint_sha256=self.base_sha,
            event=event(6, 1, 0, 1),
        )
        second = load_journal(path, self.base_sha)
        self.assertEqual(entry['sequence'], 1)
        self.assertEqual(second['event_count'], 1)
        self.assertEqual(second['digest'], digest)
        append_event(
            path,
            expected_digest=second['digest'],
            base_checkpoint_sha256=self.base_sha,
            event=event(6, 2, 1, 2),
        )
        self.assertEqual(load_journal(path, self.base_sha)['event_count'], 2)

    def test_stale_writer_is_rejected(self):
        path = ensure_journal(self.checkpoint, self.base_sha)
        initial = load_journal(path, self.base_sha)
        _, digest = append_event(
            path,
            expected_digest=initial['digest'],
            base_checkpoint_sha256=self.base_sha,
            event=event(6, 1, 0, 1),
        )
        with self.assertRaises(RevisionConflict):
            append_event(
                path,
                expected_digest=initial['digest'],
                base_checkpoint_sha256=self.base_sha,
                event=event(6, 2, 0, 1),
            )
        self.assertEqual(load_journal(path, self.base_sha)['digest'], digest)

    def test_wrong_base_and_tampering_are_rejected(self):
        ensure_journal(self.checkpoint, self.base_sha)
        with self.assertRaises(ValueError):
            load_journal(journal_path(self.checkpoint), 'b' * 64)
        path = journal_path(self.checkpoint)
        rows = path.read_text(encoding='utf-8').splitlines()
        header = json.loads(rows[0])
        header['base_checkpoint_sha256'] = 'b' * 64
        path.write_text(
            json.dumps(header, ensure_ascii=False, sort_keys=True) + '\n',
            encoding='utf-8',
        )
        with self.assertRaises(ValueError):
            load_journal(path, 'b' * 64)

    def test_structured_and_historical_event_kinds_are_distinct(self):
        self.assertEqual(
            event_kind({
                'kind': 'structured_text',
                'key': 1,
                'identity_text': '小林',
                'fact_text': '喜欢茶',
                'query_text': None,
                'minimum_write_strength': 0.2,
                'replace_existing': False,
                'revision_after': 1,
                'identity_length': 2,
                'fact_length': 3,
            }),
            'structured_text',
        )
        self.assertEqual(
            event_kind({
                'kind': 'historical_resolution',
                'key': 1,
                'event': 2,
                'value': 3,
                'valid_at': 1,
                'decision': 'confirm',
            }),
            'historical_resolution',
        )
        self.assertEqual(
            event_kind({
                'kind': 'structured_relation',
                'entity': 1,
                'relation': 'drink_preference',
                'identity_text': '小林',
                'fact_text': '咖啡',
                'query_text': '小林喜欢喝什么',
                'minimum_write_strength': 0.2,
                'replace_existing': False,
                'retain_previous': False,
                'revision_after': 1,
                'identity_length': 2,
                'fact_length': 2,
            }),
            'structured_relation',
        )
        with self.assertRaises(ValueError):
            event_kind({'kind': 'structured_text', 'key': 1})

    def test_fact_novelty_only_on_explicit_versioned_relation_events(self):
        change = {'kind': 'structured_relation', 'entity': 1, 'relation': 'occupation', 'identity_text': 'X',
                  'fact_text': 'Y', 'query_text': None, 'minimum_write_strength': .2, 'replace_existing': True,
                  'retain_previous': True, 'revision_after': 2, 'identity_length': 1, 'fact_length': 1,
                  'novelty_basis': 'fact_content_v1'}
        path = ensure_journal(self.checkpoint, self.base_sha)
        append_event(path, expected_digest=file_sha256(path), base_checkpoint_sha256=self.base_sha, event=change)
        loaded = load_journal(path, self.base_sha)['events'][0]['event']
        self.assertEqual(loaded, {**change, 'schema_version': 2})
        for override in ({'schema_version': 1}, {'novelty_basis': 'unsupported'}, {'kind': 'structured_text'}):
            with self.assertRaises(ValueError):
                event_kind({**loaded, **override})

    def test_legacy_journal_can_be_audited_and_atomically_migrated(self):
        path = ensure_journal(self.checkpoint, self.base_sha)
        header = json.loads(
            path.read_text(encoding='utf-8').splitlines()[0]
        )
        entry = {
            'format': 'spora-structural-journal-v1',
            'kind': 'event',
            'sequence': 1,
            'base_checkpoint_sha256': self.base_sha,
            'parent_sha256': header['sha256'],
            'event': event(6, 1, 0, 1),
        }
        entry['sha256'] = _digest(entry)
        with path.open('a', encoding='utf-8', newline='\n') as stream:
            stream.write(
                json.dumps(entry, ensure_ascii=False, sort_keys=True) + '\n'
            )
        legacy = audit_journal(path, self.base_sha)
        self.assertEqual(legacy['schema_versions'], {'1': 1})
        self.assertEqual(legacy['legacy_events'], 1)
        migrated = migrate_journal(
            path,
            expected_digest=legacy['digest'],
            base_checkpoint_sha256=self.base_sha,
        )
        self.assertEqual(migrated['schema_versions'], {'2': 1})
        self.assertEqual(migrated['legacy_events'], 0)
        restored = load_journal(path, self.base_sha)
        self.assertEqual(
            restored['events'][0]['event']['schema_version'],
            EVENT_SCHEMA_VERSION,
        )
        self.assertEqual(
            restored['events'][0]['event']['kind'],
            'finite_observation',
        )


if __name__ == '__main__':
    unittest.main()
