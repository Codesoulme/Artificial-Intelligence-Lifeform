import json
import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / 'data/spora-open-chat-heldout-v5-20261212.json'
KNOWN_DATA = (
    ROOT / 'data/chinese-foundations.json',
    ROOT / 'data/dialogue-correction-training-v1.json',
    ROOT / 'data/dialogue-composition-v1.json',
    ROOT / 'data/dialogue-open-behavior-training-v2-20261212.json',
    ROOT / 'data/dialogue-open-reasoning-training-v1-20261212.json',
    ROOT / 'data/oasst1-reviewed-open-chat-v1-20261212.json',
    ROOT / 'data/spora-open-chat-heldout-v2-20261212.json',
    ROOT / 'data/spora-open-chat-heldout-v3-20261212.json',
    ROOT / 'data/spora-open-chat-heldout-v4-20261212.json',
)


def known_questions():
    questions = set()
    for path in KNOWN_DATA:
        data = json.loads(path.read_text(encoding='utf-8'))
        for scenario in data.get('scenarios', ()):
            questions.update(turn['question'] for turn in scenario['turns'])
        for dialogue in data.get('training', ()):
            questions.update(pair[0] for pair in dialogue)
        for dialogue in data.get('dialogues', ()):
            questions.update(pair[0] for pair in dialogue.get('turns', ()))
    return questions


class OpenChatHeldoutV5Tests(unittest.TestCase):
    def test_suite_is_well_formed_and_disjoint(self):
        data = json.loads(SUITE.read_text(encoding='utf-8'))
        scenarios = data['scenarios']
        self.assertEqual(len(scenarios), 15)
        self.assertEqual(len({scenario['name'] for scenario in scenarios}), 15)
        questions = [turn['question'] for scenario in scenarios for turn in scenario['turns']]
        self.assertEqual(len(questions), 24)
        self.assertEqual(len(set(questions)), 24)
        self.assertFalse(set(questions) & known_questions())
        for scenario in scenarios:
            self.assertTrue(scenario['turns'])
            for turn in scenario['turns']:
                self.assertTrue(turn['question'].strip())
                self.assertTrue(turn['required'])
                for pattern in (*turn['required'], *turn.get('forbidden', ())):
                    re.compile(pattern)


if __name__ == '__main__':
    unittest.main()
