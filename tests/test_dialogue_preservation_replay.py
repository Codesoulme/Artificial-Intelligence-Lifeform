import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/dialogue-preservation-replay-v1-20261212.json'


class PreservationReplayTests(unittest.TestCase):
    def test_scope_and_dialogue_shape(self):
        data = json.loads(DATA.read_text(encoding='utf-8'))
        self.assertEqual(data['format'], 'spora-preservation-sft-v1')
        self.assertEqual(len(data['training']), 10)
        self.assertTrue(all(len(dialogue) == 2 for dialogue in data['training']))
        self.assertTrue(all(len(pair) == 2 for dialogue in data['training'] for pair in dialogue))
        questions = [pair[0] for dialogue in data['training'] for pair in dialogue]
        self.assertEqual(len(questions), len(set(questions)))


if __name__ == '__main__':
    unittest.main()
