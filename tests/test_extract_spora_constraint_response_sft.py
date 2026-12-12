import json
import unittest
from pathlib import Path

from scripts.extract_spora_constraint_response_sft import extract


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/spora-constraint-state-v1-20261212'


class ConstraintResponseSFTExtractionTests(unittest.TestCase):
    def test_extracts_only_state_conditioned_responses(self):
        payload = json.loads((DATA / 'train.json').read_text(encoding='utf-8'))
        result = extract(payload)
        self.assertEqual(result['format'], 'spora-constraint-response-sft-v1')
        self.assertEqual(result['counts'], {'dialogues': 192, 'pairs': 192})
        self.assertTrue(all(
            len(dialogue) == 1 and dialogue[0][0].startswith('当前约束状态：')
            for dialogue in result['training']
        ))


if __name__ == '__main__':
    unittest.main()
