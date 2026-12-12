import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from spora.recovery_bundle_store import (
    activate_bundle,
    create_bundle,
    inspect_bundle,
    load_active_bundle,
    rollback_bundle,
)


class RecoveryBundleStoreTests(unittest.TestCase):
    def setUp(self):
        self.stack = TemporaryDirectory()
        self.root = Path(self.stack.name) / 'store'
        self.source_one = Path(self.stack.name) / 'one.pt'
        self.source_two = Path(self.stack.name) / 'two.json'
        self.source_one.write_bytes(b'one')
        self.source_two.write_text('{"value": 2}', encoding='utf-8')

    def tearDown(self):
        self.stack.cleanup()

    def test_bundle_is_verified_and_pointer_is_atomic(self):
        first = create_bundle(
            self.root,
            'bundle-1',
            {'weights.pt': self.source_one, 'state.json': self.source_two},
            metadata={'run': 'synthetic'},
        )
        sizes = {row['path']: row['size'] for row in first['files']}
        self.assertEqual(sizes, {'state.json': 12, 'weights.pt': 3})
        self.assertEqual(inspect_bundle(self.root, 'bundle-1')['bundle_id'], 'bundle-1')
        pointer = activate_bundle(
            self.root,
            'bundle-1',
            expected_manifest_sha256=first['manifest_sha256'],
        )
        self.assertEqual(pointer['generation'], 1)
        active = load_active_bundle(self.root)
        self.assertEqual(active['bundle']['metadata']['run'], 'synthetic')

    def test_tampering_extra_files_and_path_escape_are_rejected(self):
        create_bundle(self.root, 'bundle-1', {'file.bin': self.source_one})
        path = self.root / 'bundles' / 'bundle-1' / 'file.bin'
        path.write_bytes(b'tampered')
        with self.assertRaisesRegex(ValueError, 'verification failed'):
            inspect_bundle(self.root, 'bundle-1')
        with self.assertRaisesRegex(ValueError, 'escapes'):
            create_bundle(self.root, 'bundle-2', {'../escape': self.source_one})

    def test_activation_failure_keeps_previous_pointer(self):
        first = create_bundle(self.root, 'bundle-1', {'file.bin': self.source_one})
        activate_bundle(self.root, 'bundle-1', expected_manifest_sha256=first['manifest_sha256'])
        create_bundle(self.root, 'bundle-2', {'file.bin': self.source_two})
        with patch(
            'spora.recovery_bundle_store.os.replace',
            side_effect=OSError('injected pointer crash'),
        ):
            with self.assertRaisesRegex(OSError, 'injected'):
                activate_bundle(self.root, 'bundle-2')
        active = load_active_bundle(self.root)
        self.assertEqual(active['pointer']['bundle_id'], 'bundle-1')

    def test_rollback_switches_to_previous_bundle_and_can_roll_forward(self):
        first = create_bundle(self.root, 'bundle-1', {'file.bin': self.source_one})
        activate_bundle(self.root, 'bundle-1', expected_manifest_sha256=first['manifest_sha256'])
        second = create_bundle(self.root, 'bundle-2', {'file.bin': self.source_two})
        activate_bundle(self.root, 'bundle-2', expected_manifest_sha256=second['manifest_sha256'])
        rolled = rollback_bundle(self.root, expected_active_bundle_id='bundle-2')
        self.assertEqual(rolled['bundle_id'], 'bundle-1')
        self.assertEqual(rolled['previous_bundle_id'], 'bundle-2')
        rolled_forward = rollback_bundle(self.root, expected_active_bundle_id='bundle-1')
        self.assertEqual(rolled_forward['bundle_id'], 'bundle-2')

    def test_pointer_checksum_and_backup_recover_single_copy_corruption(self):
        create_bundle(self.root, 'bundle-1', {'file.bin': self.source_one})
        activate_bundle(self.root, 'bundle-1')
        active = self.root / 'active.json'
        payload = json.loads(active.read_text(encoding='utf-8'))
        payload['payload']['generation'] = 99
        active.write_text(json.dumps(payload), encoding='utf-8')
        restored = load_active_bundle(self.root)
        self.assertEqual(restored['pointer_source'], 'active.json.bak')
        self.assertTrue(restored['pointer_fallback'])
        self.assertEqual(restored['pointer']['bundle_id'], 'bundle-1')
        backup = self.root / 'active.json.bak'
        backup.write_text('{bad', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'No valid recovery pointer'):
            load_active_bundle(self.root)

    def test_duplicate_bundle_and_unexpected_files_are_rejected(self):
        first = create_bundle(self.root, 'bundle-1', {'file.bin': self.source_one})
        with self.assertRaises(FileExistsError):
            create_bundle(self.root, 'bundle-1', {'file.bin': self.source_two})
        (self.root / 'bundles' / 'bundle-1' / 'extra.txt').write_text('extra', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'unexpected'):
            inspect_bundle(self.root, 'bundle-1')
        self.assertTrue(first['manifest_sha256'])

    def test_missing_bundle_file_and_manifest_change_are_rejected_by_active_load(self):
        bundle = create_bundle(
            self.root,
            'bundle-1',
            {'weights.pt': self.source_one, 'state.json': self.source_two},
        )
        activate_bundle(
            self.root,
            'bundle-1',
            expected_manifest_sha256=bundle['manifest_sha256'],
        )
        (self.root / 'bundles' / 'bundle-1' / 'state.json').unlink()
        with self.assertRaisesRegex(ValueError, 'verification failed'):
            load_active_bundle(self.root)

    def test_manifest_field_change_breaks_pointer_digest(self):
        bundle = create_bundle(self.root, 'bundle-1', {'file.bin': self.source_one})
        activate_bundle(
            self.root,
            'bundle-1',
            expected_manifest_sha256=bundle['manifest_sha256'],
        )
        manifest_path = self.root / 'bundles' / 'bundle-1' / 'manifest.json'
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        manifest['metadata']['tampered'] = True
        manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'differs from its pointer'):
            load_active_bundle(self.root)


if __name__ == '__main__':
    unittest.main()
