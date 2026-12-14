import unittest

from scripts.deepseek_spora_intent_contrast_probe import NAMES, build_examples


class IntentContrastProbeTests(unittest.TestCase):
    def test_splits_use_distinct_names_and_sentences(self):
        keys = ('train', 'cal', 'test')
        for i, left in enumerate(keys):
            self.assertTrue(any(row['label'] for row in build_examples(left)))
            self.assertTrue(any(not row['label'] for row in build_examples(left)))
            for right in keys[i + 1:]:
                self.assertFalse(set(NAMES[left]) & set(NAMES[right]))
                self.assertFalse({row['text'] for row in build_examples(left)} &
                                 {row['text'] for row in build_examples(right)})


if __name__ == '__main__':
    unittest.main()
