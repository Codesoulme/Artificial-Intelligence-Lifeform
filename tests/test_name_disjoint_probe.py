import hashlib
import unittest
from unittest.mock import patch

from scripts.deepseek_spora_name_disjoint_probe import select_rows


class NameDisjointProbeTests(unittest.TestCase):
    def test_selection_checks_source_digest_and_group(self):
        text = '某人在今天喜欢喝茶'
        source = [{'text': text, 'entities': []}]
        digest = hashlib.sha256(text.encode('utf-8')).hexdigest()
        manifest = {'partitions': {'train': [{'source_index': 0, 'text_sha256': digest}]}}
        with patch('scripts.deepseek_spora_name_disjoint_probe.COUNTS', {'train': {'none': 1}}):
            selected = select_rows(source, manifest)
            self.assertEqual(selected['train'][0]['digest'], digest)
            manifest['partitions']['train'][0]['text_sha256'] = 'wrong'
            with self.assertRaisesRegex(ValueError, 'digest mismatch'):
                select_rows(source, manifest)


if __name__ == '__main__':
    unittest.main()
