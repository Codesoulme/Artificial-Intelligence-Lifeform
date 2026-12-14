import json
import tempfile
import unittest
from pathlib import Path

from spora.runtime_binding import (
    create_binding,
    load_binding,
    save_binding,
    verify_binding,
)


class RuntimeBindingTests(unittest.TestCase):
    def test_binding_detects_file_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root/'component.bin'
            source.write_bytes(b'first')
            binding = create_binding(root, {'component': source}, {'mode': 'free'})
            path = root/'runtime-binding.json'
            digest = save_binding(path, binding)
            loaded, loaded_digest = load_binding(path)
            self.assertEqual(loaded_digest, digest)
            self.assertEqual(
                verify_binding(loaded, root, expected_values={'mode': 'free'}),
                digest,
            )
            source.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'file changed'):
                verify_binding(loaded, root)

    def test_binding_digest_cannot_be_replaced(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root/'component.bin'
            source.write_bytes(b'first')
            binding = create_binding(root, {'component': source})
            path = root/'runtime-binding.json'
            save_binding(path, binding)
            payload = json.loads(path.read_text(encoding='utf-8'))
            payload['binding_sha256'] = '0' * 64
            path.write_text(json.dumps(payload), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'digest mismatch'):
                load_binding(path)


if __name__ == '__main__':
    unittest.main()
