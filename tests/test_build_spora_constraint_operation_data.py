import json
import unittest
from pathlib import Path

from spora.research_constraint_operation_router import LABELS


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/spora-constraint-operations-v1-20261212.json'


class ConstraintOperationDataTests(unittest.TestCase):
    def test_split_counts_and_disjoint_text(self):
        payload = json.loads(DATA.read_text(encoding='utf-8'))
        self.assertEqual({name: len(payload[name]) for name in ('train', 'calibration', 'test')}, {
            'train': 56, 'calibration': 28, 'test': 28,
        })
        splits = [{row['text'] for row in payload[name]} for name in ('train', 'calibration', 'test')]
        self.assertFalse(splits[0] & splits[1])
        self.assertFalse(splits[0] & splits[2])
        self.assertFalse(splits[1] & splits[2])
        for name in ('train', 'calibration', 'test'):
            self.assertTrue(all(row['label'] in LABELS for row in payload[name]))


if __name__ == '__main__':
    unittest.main()
