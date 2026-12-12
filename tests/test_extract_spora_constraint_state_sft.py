import json
import unittest
from pathlib import Path

from scripts.extract_spora_constraint_state_sft import extract


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/spora-constraint-state-v1-20261212'


class ConstraintStateSFTExtractionTests(unittest.TestCase):
    def test_extracts_only_state_summary_examples(self):
        payload = json.loads((DATA / 'train.json').read_text(encoding='utf-8'))
        result = extract(payload)
        self.assertEqual(result['format'], 'spora-state-summary-sft-v1')
        self.assertEqual(result['counts']['dialogues'], 240)
        self.assertTrue(all(len(dialogue) == 1 for dialogue in result['training']))
        self.assertTrue(all(
            dialogue[0][0].startswith('阅读下面的对话')
            or dialogue[0][0] == '只输出当前约束状态 JSON，不要解释。'
            for dialogue in result['training']
        ))


if __name__ == '__main__':
    unittest.main()
