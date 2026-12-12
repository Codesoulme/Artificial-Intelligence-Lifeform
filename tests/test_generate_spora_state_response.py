import unittest

from scripts.generate_spora_state_response import build


class StateResponseGeneratorTests(unittest.TestCase):
    def test_splits_are_aligned_and_disjoint(self):
        train = build('train')
        dev = build('dev')
        self.assertGreaterEqual(len(train['examples']), 50)
        self.assertGreaterEqual(len(dev['examples']), 50)
        train_prompts = {
            message['content']
            for example in train['examples']
            for message in example['messages']
            if message['role'] == 'user'
        }
        dev_prompts = {
            message['content']
            for example in dev['examples']
            for message in example['messages']
            if message['role'] == 'user'
        }
        self.assertFalse(train_prompts & dev_prompts)
        for example in train['examples'] + dev['examples']:
            self.assertEqual(example['messages'][0]['role'], 'user')
            self.assertEqual(example['messages'][1]['role'], 'assistant')
            self.assertIn('[STATE]', example['messages'][0]['content'])


if __name__ == '__main__':
    unittest.main()
