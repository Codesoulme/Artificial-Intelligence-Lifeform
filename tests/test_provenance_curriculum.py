import json
from pathlib import Path
import unittest

from scripts.generate_spora_provenance_curriculum import AXES, build_examples
from spora.dialogue_style import assistant_boilerplate


class ProvenanceCurriculumTests(unittest.TestCase):
    def test_train_and_dev_questions_are_disjoint(self):
        train = build_examples('train')
        dev = build_examples('dev')
        train_questions = {
            row['messages'][0]['content'] for row in train
        }
        dev_questions = {
            row['messages'][0]['content'] for row in dev
        }
        self.assertEqual(len(train), 80)
        self.assertEqual(len(dev), len(AXES) * 3)
        self.assertFalse(train_questions & dev_questions)

    def test_style_metric_observes_boilerplate_without_rewriting(self):
        result = assistant_boilerplate(
            '作为一个AI，我的使命是遵循相关法律法规。'
        )
        self.assertTrue(result['assistant_boilerplate'])
        self.assertIn(
            '作为一个AI',
            result['assistant_boilerplate_markers'],
        )
        self.assertFalse(
            assistant_boilerplate(
                '我的底座权重来自 DeepSeek-R1-Distill-Qwen-1.5B。'
            )['assistant_boilerplate']
        )


if __name__ == '__main__':
    unittest.main()
