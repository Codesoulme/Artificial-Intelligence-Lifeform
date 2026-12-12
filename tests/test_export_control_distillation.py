import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.export_spora_control_distillation import (
    export_distillation,
    scenario_category,
    scenario_variant,
)


class ExportControlDistillationTests(unittest.TestCase):
    def test_category_and_variant_are_explicit(self):
        self.assertEqual(scenario_category('unknown_1'), 'unknown')
        self.assertEqual(scenario_category('arithmetic_5'), 'arithmetic')
        self.assertEqual(scenario_variant('unknown_1'), 1)
        self.assertEqual(scenario_variant('arithmetic_5'), 5)
        with self.assertRaises(ValueError):
            scenario_category('missing_1')

    def test_export_splits_variant_five_and_attaches_rejected_example(self):
        categories = (
            'unknown', 'arithmetic', 'plan', 'time', 'role', 'item',
            'style', 'explain', 'ambiguity', 'paraphrase', 'order', 'absence',
        )
        with TemporaryDirectory() as directory:
            root = Path(directory)
            parent = root / 'parent.json'
            negative = root / 'negative.json'
            rollouts = {}
            negative_rollouts = {}
            for category in categories:
                for variant in range(1, 6):
                    name = f'{category}_{variant}'
                    rows = [
                        {
                            'question': f'{name}-q{index}',
                            'answer': f'{name}-a{index}',
                            'required': [],
                            'forbidden': [],
                            'passed': True,
                        }
                        for index in range(5)
                    ]
                    rollouts[name] = rows
                    bad = [dict(row) for row in rows]
                    if category == 'unknown' and variant == 1:
                        bad[0]['answer'] = 'wrong'
                        bad[0]['passed'] = False
                    negative_rollouts[name] = bad
            parent.write_text(json.dumps({'rollouts': rollouts}), encoding='utf-8')
            negative.write_text(json.dumps({'rollouts': negative_rollouts}), encoding='utf-8')
            manifest = export_distillation(parent, root / 'output', negative)
            self.assertEqual(manifest['train_examples'], 240)
            self.assertEqual(manifest['held_scenarios'], 12)
            self.assertEqual(manifest['rejected_examples'], 1)


if __name__ == '__main__':
    unittest.main()
