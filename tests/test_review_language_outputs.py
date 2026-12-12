import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.spora_review_language_outputs import apply_review, export_review


class ReviewLanguageOutputTests(unittest.TestCase):
    def test_export_and_apply_require_every_turn(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            parent = root / 'parent.json'
            parent.write_text(json.dumps({
                'rollouts': {
                    'scenario-a': [
                        {
                            'question': 'q1',
                            'answer': 'a1',
                            'passed': True,
                            'required': ['x'],
                            'forbidden': [],
                        },
                        {
                            'question': 'q2',
                            'answer': 'a2',
                            'passed': False,
                            'required': [],
                            'forbidden': ['y'],
                        },
                    ],
                },
            }), encoding='utf-8')
            queue = root / 'queue.jsonl'
            self.assertEqual(export_review(parent, queue), 2)
            reviews = [
                json.loads(line) for line in queue.read_text(encoding='utf-8').splitlines()
            ]
            self.assertEqual([row['id'] for row in reviews], [
                'scenario-a:1',
                'scenario-a:2',
            ])
            reviews[0]['passed'] = True
            reviews[1]['passed'] = True
            reviews[0]['severe_repetition'] = False
            reviews[1]['severe_repetition'] = True
            review_path = root / 'review.jsonl'
            review_path.write_text(
                ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in reviews),
                encoding='utf-8',
            )
            output = root / 'manual.json'
            result = apply_review(parent, review_path, output)
            self.assertEqual(result['reviewed_turns'], 2)
            self.assertEqual(result['passed_turns'], 2)
            self.assertEqual(result['severe_repetition_rate'], .5)

            review_path.write_text(
                json.dumps(reviews[0], ensure_ascii=False) + '\n',
                encoding='utf-8',
            )
            with self.assertRaises(ValueError):
                apply_review(parent, review_path, root / 'missing.json')


if __name__ == '__main__':
    unittest.main()
