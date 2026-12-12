import json
import unittest

from scripts.generate_spora_grounded_dialogue import build


class GroundedDialogueGeneratorTests(unittest.TestCase):
    def test_train_and_dev_are_well_formed_and_disjoint(self):
        train = build('train')
        dev = build('dev')
        self.assertGreaterEqual(len(train['examples']), 100)
        self.assertGreaterEqual(len(dev['examples']), 45)
        train_questions = {
            message['content']
            for example in train['examples']
            for message in example['messages']
            if message['role'] == 'user'
        }
        dev_questions = {
            message['content']
            for example in dev['examples']
            for message in example['messages']
            if message['role'] == 'user'
        }
        self.assertFalse(train_questions & dev_questions)
        for example in train['examples'] + dev['examples']:
            self.assertIn(example['category'], {
                'item', 'style', 'format', 'explain', 'ambiguity',
                'arithmetic', 'plan', 'unknown', 'role',
            })
            self.assertEqual(example['messages'][-1]['role'], 'assistant')
            self.assertTrue(all(
                message['role'] == ('assistant' if index % 2 else 'user')
                for index, message in enumerate(example['messages'])
            ))


if __name__ == '__main__':
    unittest.main()
