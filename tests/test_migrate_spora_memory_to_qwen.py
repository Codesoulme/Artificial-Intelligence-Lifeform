from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.migrate_spora_memory_to_qwen import FORMATS, load_source


class MigrateSPORAMemoryToQwenTests(unittest.TestCase):
    def test_source_formats_cover_supported_structural_checkpoints(self):
        self.assertEqual(
            FORMATS,
            {
                'spora-integrated-open-base-v2',
                'spora-integrated-open-base-v3',
                'spora-integrated-open-base-v4',
            },
        )

    def test_missing_source_preserves_error(self):
        with TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                load_source(Path(directory) / 'missing.pt')


if __name__ == '__main__':
    unittest.main()
