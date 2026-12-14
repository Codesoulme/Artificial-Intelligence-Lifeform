import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.prepare_spora_growth_case_splits import (
    PROTOCOL,
    SOURCE,
    prepare_case_splits,
)
from spora.growth_evaluation import (
    CASE_SPLIT_FORMAT,
    file_sha256,
    growth_case_digest,
)


class PrepareSporaGrowthCaseSplitsTests(unittest.TestCase):
    def test_prepares_protocol_bound_disjoint_case_manifests(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / 'case-splits'
            bindings = prepare_case_splits(SOURCE, PROTOCOL, output)

            self.assertEqual(
                {name: row['count'] for name, row in bindings['cases'].items()},
                {'development': 2, 'heldout_new': 2,
                 'heldout_regression': 2, 'recovery': 2},
            )
            seen_groups = set()
            for split, row in bindings['cases'].items():
                artifact = Path(row['artifact']['path'])
                manifest = json.loads(artifact.read_text(encoding='utf-8'))
                self.assertEqual(manifest['format'], CASE_SPLIT_FORMAT)
                self.assertEqual(manifest['split'], split)
                self.assertEqual(row['artifact']['sha256'], file_sha256(artifact))
                self.assertEqual(row['case_digest'], growth_case_digest(manifest['cases']))
                groups = {case['independence_group_id'] for case in manifest['cases']}
                self.assertFalse(seen_groups & groups)
                seen_groups |= groups

    def test_refuses_to_overwrite_existing_output(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / 'existing'
            output.mkdir()
            marker = output / 'keep.txt'
            marker.write_text('keep', encoding='utf-8')

            with self.assertRaises(FileExistsError):
                prepare_case_splits(SOURCE, PROTOCOL, output)

            self.assertEqual(marker.read_text(encoding='utf-8'), 'keep')

    def test_rejects_entity_group_split_leakage_before_writing(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source_path = root / 'source.json'
            source = json.loads(SOURCE.read_text(encoding='utf-8'))
            source['cases'][2]['independence_group_id'] = (
                source['cases'][0]['independence_group_id']
            )
            source_path.write_text(json.dumps(source, ensure_ascii=False), encoding='utf-8')
            output = root / 'case-splits'

            with self.assertRaisesRegex(ValueError, 'crosses evaluation splits'):
                prepare_case_splits(source_path, PROTOCOL, output)

            self.assertFalse(output.exists())

    def test_rejects_selector_key_identity_mismatch(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source_path = root / 'source.json'
            source = json.loads(SOURCE.read_text(encoding='utf-8'))
            source['cases'][0]['payload']['entity_key'] = 0
            source_path.write_text(json.dumps(source, ensure_ascii=False), encoding='utf-8')

            with self.assertRaisesRegex(ValueError, 'not bound to its enrolled key'):
                prepare_case_splits(source_path, PROTOCOL, root / 'case-splits')


if __name__ == '__main__':
    unittest.main()
