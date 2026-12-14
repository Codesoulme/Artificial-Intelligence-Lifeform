from pathlib import Path
import tempfile
import unittest

from spora.structural_snapshot import (
    cleanup_generations,
    load_manifest,
    manifest_path,
    publish_manifest,
)


class StructuralSnapshotTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.profile = self.root / 'individual.pt'
        self.profile.write_bytes(b'base')
        self.generations = self.root / 'individual.pt.generations'
        self.generations.mkdir()

    def tearDown(self):
        self.temporary.cleanup()

    def generation(self, number):
        checkpoint = self.generations / f'snapshot-{number:08d}.pt'
        journal = Path(str(checkpoint) + '.journal.jsonl')
        checkpoint.write_bytes(f'checkpoint-{number}'.encode())
        journal.write_bytes(f'journal-{number}\n'.encode())
        return checkpoint, journal

    def test_manifest_publishes_and_resolves_generation_files(self):
        checkpoint, journal = self.generation(1)
        first = publish_manifest(
            self.profile,
            checkpoint=checkpoint,
            journal=journal,
            generation=1,
        )
        self.assertEqual(first['checkpoint_path'], checkpoint)
        self.assertEqual(first['journal_path'], journal)
        self.assertEqual(load_manifest(self.profile)['generation'], 1)
        checkpoint2, journal2 = self.generation(2)
        second = publish_manifest(
            self.profile,
            checkpoint=checkpoint2,
            journal=journal2,
            generation=2,
            previous_manifest_sha256=first['sha256'],
        )
        self.assertEqual(second['generation'], 2)
        self.assertEqual(
            second['previous_manifest_sha256'],
            first['sha256'],
        )

    def test_missing_invalid_and_escaping_manifests_fail_closed(self):
        checkpoint, journal = self.generation(1)
        publish_manifest(
            self.profile,
            checkpoint=checkpoint,
            journal=journal,
            generation=1,
        )
        checkpoint.write_bytes(b'tampered')
        with self.assertRaises(ValueError):
            load_manifest(self.profile)
        manifest_path(self.profile).write_text('{}', encoding='utf-8')
        with self.assertRaises(ValueError):
            load_manifest(self.profile)
        outside = self.root.parent / 'outside.pt'
        outside.write_bytes(b'outside')
        with self.assertRaises(ValueError):
            publish_manifest(
                self.profile,
                checkpoint=outside,
                journal=journal,
                generation=2,
            )

    def test_cleanup_keeps_the_active_retention_window(self):
        paths = [self.generation(number) for number in (1, 2, 3)]
        for number, (checkpoint, journal) in enumerate(paths, start=1):
            publish_manifest(
                self.profile,
                checkpoint=checkpoint,
                journal=journal,
                generation=number,
            )
        deleted = cleanup_generations(
            self.profile,
            active_generation=3,
            keep=2,
        )
        self.assertEqual(deleted, [str(paths[0][0])])
        self.assertFalse(paths[0][0].exists())
        self.assertFalse(paths[0][1].exists())
        self.assertTrue(paths[1][0].exists())
        self.assertTrue(paths[2][0].exists())


if __name__ == '__main__':
    unittest.main()
