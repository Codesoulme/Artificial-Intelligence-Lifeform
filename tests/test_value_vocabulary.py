import unittest

from spora.value_vocabulary import VALUE_WORDS, value_word


class ValueVocabularyTests(unittest.TestCase):
    def test_native_memory_indices_have_one_canonical_word_mapping(self):
        self.assertEqual(
            VALUE_WORDS,
            ('茶', '咖啡', '牛奶', '果汁', '豆浆', '可乐', '水', '酸奶'),
        )
        self.assertEqual(value_word(1), '咖啡')
        self.assertEqual(value_word(2), '牛奶')

    def test_unknown_or_noninteger_indices_fail_closed(self):
        for index in (-1, len(VALUE_WORDS), 16, True, 1.0, '1'):
            with self.subTest(index=index):
                with self.assertRaises(ValueError):
                    value_word(index)


if __name__ == '__main__':
    unittest.main()
