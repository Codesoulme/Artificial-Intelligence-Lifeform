import json
import unittest
from pathlib import Path

from spora.research_constraint_parser import compile_constraint_state


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/spora-constraint-state-v1-20261212/development.json'


class ConstraintParserTests(unittest.TestCase):
    def test_replays_all_development_edit_trajectories(self):
        payload = json.loads(DATA.read_text(encoding='utf-8'))
        primary = payload['training'][::7]
        for dialogue, preference in zip(primary, payload['preferences'], strict=True):
            state = compile_constraint_state(question for question, _ in dialogue)
            self.assertEqual(state.canonical(), preference['state'])


if __name__ == '__main__':
    unittest.main()
