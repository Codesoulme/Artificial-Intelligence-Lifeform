import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


class StructuredRecallBenchmarkTests(unittest.TestCase):
    def test_dataset_has_unique_records_and_valid_expectations(self):
        payload = json.loads(
            (
                ROOT / 'data/spora-structured-recall-paraphrase-v1.json'
            ).read_text(encoding='utf-8')
        )
        self.assertEqual(
            payload['format'],
            'spora-structured-recall-paraphrase-v1',
        )
        records = payload['records']
        cases = payload['cases']
        keys = [row['key'] for row in records]
        self.assertEqual(len(keys), len(set(keys)))
        known = set(keys)
        for row in cases:
            expected = row['expected_key']
            self.assertTrue(expected is None or expected in known)
        self.assertEqual(
            sum(row['expected_key'] is not None for row in cases),
            18,
        )
        self.assertEqual(
            sum(row['expected_key'] is None for row in cases),
            7,
        )


if __name__ == '__main__':
    unittest.main()
