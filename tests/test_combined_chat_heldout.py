import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.combine_spora_chat_heldout import combine


class CombinedChatHeldoutTests(unittest.TestCase):
    def test_combines_sources_without_changing_turns(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / 'first.json'
            second = root / 'second.json'
            first.write_text(json.dumps({
                'scenarios': [{
                    'name': 'a',
                    'turns': [{'question': 'q1', 'required': ['x']}],
                }],
            }), encoding='utf-8')
            second.write_text(json.dumps({
                'scenarios': [{
                    'name': 'a',
                    'turns': [{'question': 'q2', 'forbidden': ['y']}],
                }],
            }), encoding='utf-8')
            result = combine((first, second))
            self.assertEqual(len(result['scenarios']), 2)
            self.assertEqual(
                [scenario['name'] for scenario in result['scenarios']],
                ['first/a', 'second/a'],
            )
            self.assertEqual(
                result['scenarios'][1]['turns'][0]['forbidden'],
                ['y'],
            )


if __name__ == '__main__':
    unittest.main()
