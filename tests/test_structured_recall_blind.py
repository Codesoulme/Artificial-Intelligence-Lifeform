import unittest

from scripts.generate_structured_recall_blind import (
    canonicalize_question,
    parse_questions,
    relation_content_valid,
)


class StructuredRecallBlindTests(unittest.TestCase):
    def test_parser_accepts_arrays_and_single_question_objects(self):
        self.assertEqual(
            parse_questions('["小梅喜欢喝什么？"]'),
            ['小梅喜欢喝什么？'],
        )
        self.assertEqual(
            parse_questions('{"question":"小梅喜欢喝什么？"}'),
            ['小梅喜欢喝什么？'],
        )

    def test_question_pronoun_is_canonicalized_to_the_record_identity(self):
        self.assertEqual(
            canonicalize_question('请问你喜欢喝什么？', '小梅'),
            '请问小梅喜欢喝什么？',
        )
        self.assertEqual(
            canonicalize_question('她住在哪里？', '小雨'),
            '小雨住在哪里？',
        )

    def test_relation_content_filter_rejects_off_topic_age_questions(self):
        self.assertTrue(
            relation_content_valid('小岚今年几岁？', 'age')
        )
        self.assertFalse(
            relation_content_valid('小岚是小岚吗？', 'age')
        )
        self.assertFalse(
            relation_content_valid('小岚住在哪里？', 'age')
        )


if __name__ == '__main__':
    unittest.main()
