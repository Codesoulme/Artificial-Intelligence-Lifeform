import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/spora-constraint-slot-holdout-v1-20261212.json'
DATA_V2 = ROOT / 'data/spora-constraint-slot-holdout-v2-20261212.json'
TRAIN = ROOT / 'data/spora-constraint-operations-v1-20261212.json'


class ConstraintSlotHoldoutTests(unittest.TestCase):
    def test_holdout_is_disjoint_and_balanced(self):
        holdout = json.loads(DATA.read_text(encoding='utf-8'))
        train = json.loads(TRAIN.read_text(encoding='utf-8'))
        training_texts = {
            row['text']
            for split in ('train', 'calibration', 'test')
            for row in train[split]
        }
        texts = [row['text'] for row in holdout['examples']]
        self.assertEqual(len(texts), 60)
        self.assertEqual(len(texts), len(set(texts)))
        self.assertFalse(set(texts) & training_texts)

        holdout_v2 = json.loads(DATA_V2.read_text(encoding='utf-8'))
        v2_texts = [row['text'] for row in holdout_v2['examples']]
        self.assertEqual(len(v2_texts), 40)
        self.assertFalse(set(v2_texts) & training_texts)
        self.assertFalse(set(v2_texts) & set(texts))


if __name__ == '__main__':
    unittest.main()
