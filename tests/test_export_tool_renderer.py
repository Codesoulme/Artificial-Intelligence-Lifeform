import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.export_spora_tool_renderer import export_renderer


class ExportToolRendererTests(unittest.TestCase):
    def test_renderer_export_uses_tool_context_and_holds_variant_five(self):
        categories = ('arithmetic', 'plan', 'explain', 'order')
        rollouts = {}
        for category in categories:
            for variant in range(1, 6):
                name = f'{category}_{variant}'
                if category == 'arithmetic':
                    questions = [
                        f'{10 + index}+{5 + index}等于多少？只给数字。'
                        for index in range(5)
                    ]
                elif category == 'order':
                    questions = [
                        f'把3、1、{index + 2}从小到大排列。'
                        for index in range(5)
                    ]
                elif category == 'plan':
                    questions = [
                        f'给我一个三步的任务{index}计划，用编号。'
                        for index in range(5)
                    ]
                else:
                    questions = [
                        f'用简单的话解释洗手第{index}种场景。'
                        for index in range(5)
                    ]
                rollouts[name] = [
                    {
                        'question': question,
                        'answer': 'correct',
                        'required': [],
                        'forbidden': [],
                        'passed': True,
                    }
                    for question in questions
                ]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            parent = root / 'parent.json'
            parent.write_text(json.dumps({'rollouts': rollouts}), encoding='utf-8')
            manifest = export_renderer(parent, root / 'output')
            self.assertEqual(manifest['train_examples'], 80)
            self.assertEqual(manifest['held_scenarios'], 4)
            self.assertEqual(manifest['held_turns'], 20)
            training = json.loads(
                (root / 'output' / 'behavior-train.json').read_text(encoding='utf-8')
            )
            self.assertIn(
                '[VERIFIED_TOOL_RESULT]',
                training['examples'][0]['messages'][0]['content'],
            )


if __name__ == '__main__':
    unittest.main()
