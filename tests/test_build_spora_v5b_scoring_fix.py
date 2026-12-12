import json
import unittest
from pathlib import Path

from scripts.build_spora_v5b_scoring_fix import OUTPUT, SOURCE


class V5BScoringFixTests(unittest.TestCase):
    def test_questions_are_unchanged(self):
        source = json.loads(SOURCE.read_text(encoding='utf-8'))
        fixed = json.loads(OUTPUT.read_text(encoding='utf-8'))
        source_questions = [
            turn['question']
            for scenario in source['scenarios']
            for turn in scenario['turns']
        ]
        fixed_questions = [
            turn['question']
            for scenario in fixed['scenarios']
            for turn in scenario['turns']
        ]
        self.assertEqual(fixed_questions, source_questions)
        self.assertEqual(
            fixed['scoring_correction']['changed_scenarios'],
            ['ambiguous_delete', 'season_explanation'],
        )
        self.assertIn('为什么', fixed['scenarios'][8]['turns'][0]['forbidden'])
        self.assertIn('离太阳远近', fixed['scenarios'][11]['turns'][0]['forbidden'])


if __name__ == '__main__':
    unittest.main()
