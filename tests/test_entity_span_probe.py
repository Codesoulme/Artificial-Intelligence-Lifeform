import unittest

from scripts.deepseek_spora_entity_span_probe import NAMES, classify, make_rows, runs
from scripts.deepseek_spora_entity_span_stress import locate


class EntitySpanProbeTests(unittest.TestCase):
    def test_disconnected_predictions_are_not_one_span(self):
        self.assertEqual(runs([0, 1, 4, 5]), [[0, 1], [4, 5]])
        self.assertEqual(classify([0.9, 0.8, 0.1, 0.7], 0.7), [[0, 1], [3]])
        self.assertEqual(classify([0.2, 0.1], 0.7), [])

    def test_splits_and_repeated_name_annotations(self):
        self.assertFalse(set(NAMES['train']) & set(NAMES['test']))
        self.assertFalse({row['text'] for row in make_rows('train')} &
                         {row['text'] for row in make_rows('test')})
        self.assertEqual(locate('小林问小林', ('小林', '小林')), [[0, 2], [3, 5]])
        with self.assertRaisesRegex(ValueError, 'Missing'):
            locate('小林', ('阿宁',))


if __name__ == '__main__':
    unittest.main()
