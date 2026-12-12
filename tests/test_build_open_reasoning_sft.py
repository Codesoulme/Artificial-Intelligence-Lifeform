import unittest

from scripts.build_open_reasoning_sft import build


class BuildOpenReasoningTests(unittest.TestCase):
    def test_splits_are_disjoint_and_valid(self):
        train, development = build(200, 7)
        self.assertEqual(len(train), 160)
        self.assertEqual(len(development), 40)
        train_dialogues = {
            tuple(user for user, _ in dialogue) for dialogue in train
        }
        development_dialogues = {
            tuple(user for user, _ in dialogue) for dialogue in development
        }
        self.assertFalse(train_dialogues & development_dialogues)
        for dialogue in train + development:
            self.assertGreaterEqual(len(dialogue), 1)
            for user, answer in dialogue:
                self.assertTrue(user)
                self.assertTrue(answer)


if __name__ == '__main__':
    unittest.main()
