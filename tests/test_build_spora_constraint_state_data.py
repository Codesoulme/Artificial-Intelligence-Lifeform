import json
import unittest
from pathlib import Path

from spora.research_constraint_state import ConstraintState, check_response


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/spora-constraint-state-v1-20261212'


class ConstraintStateDataTests(unittest.TestCase):
    def test_counts_and_exact_preference_checks(self):
        train = json.loads((DATA / 'train.json').read_text(encoding='utf-8'))
        development = json.loads((DATA / 'development.json').read_text(encoding='utf-8'))
        self.assertEqual(train['counts'], {'dialogues': 336, 'pairs': 624, 'preferences': 48})
        self.assertEqual(development['counts'], {'dialogues': 168, 'pairs': 312, 'preferences': 24})
        for payload in (train, development):
            for preference in payload['preferences']:
                state = ConstraintState()
                for item in preference['state']['active']:
                    state.add(item['family'], item['value'])
                self.assertEqual(check_response(preference['chosen'], state), [])
                self.assertTrue(check_response(preference['rejected'], state))
                self.assertNotEqual(preference['chosen'], preference['rejected'])

    def test_train_and_development_do_not_share_exact_questions(self):
        train = json.loads((DATA / 'train.json').read_text(encoding='utf-8'))
        development = json.loads((DATA / 'development.json').read_text(encoding='utf-8'))
        train_questions = {
            question
            for dialogue in train['training']
            for question in (dialogue[0][0], dialogue[-1][0])
        }
        dev_questions = {
            question
            for dialogue in development['training']
            for question in (dialogue[0][0], dialogue[-1][0])
        }
        self.assertFalse(train_questions & dev_questions)


if __name__ == '__main__':
    unittest.main()
