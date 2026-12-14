import unittest

from spora.structured_recall import (
    fact_relevance,
    identity_matches,
    relation_match,
    relation_label_match,
)


class StructuredRecallTests(unittest.TestCase):
    def test_identity_aliases_match_but_relations_do_not(self):
        self.assertTrue(identity_matches('小梅喜欢喝什么？', '小梅'))
        self.assertTrue(identity_matches('梅梅喜欢喝什么？', '小梅'))
        self.assertFalse(identity_matches('小梅的朋友喜欢喝什么？', '小梅'))

    def test_fact_relevance_requires_question_fact_overlap(self):
        relevant = fact_relevance(
            '小梅喜欢喝什么？',
            '小梅',
            '喜欢喝咖啡',
        )
        self.assertTrue(relevant['matched'])
        unrelated = fact_relevance(
            '小梅今天心情如何？',
            '小梅',
            '喜欢喝咖啡',
        )
        self.assertFalse(unrelated['matched'])
        short = fact_relevance('阿明在杭州吗？', '阿明', '杭州')
        self.assertTrue(short['matched'])

    def test_relation_synonyms_match_without_generic_word_false_positive(self):
        for question in (
            '小梅平时爱喝什么？',
            '小梅最常喝什么？',
            '小梅喜欢喝哪类饮品？',
        ):
            with self.subTest(question=question):
                result = fact_relevance(
                    question,
                    '小梅',
                    '喜欢喝咖啡',
                )
                self.assertTrue(result['matched'])
                self.assertEqual(
                    result['relation'],
                    'drink_preference',
                )
        false_positive = fact_relevance(
            '小梅喜欢什么颜色？',
            '小梅',
            '喜欢喝咖啡',
        )
        self.assertFalse(false_positive['matched'])
        self.assertIsNone(false_positive['relation'])

    def test_residence_relation_requires_the_same_relation(self):
        self.assertEqual(
            relation_match('阿明住在哪里？', '住在杭州'),
            'residence',
        )
        self.assertEqual(
            relation_match('阿明家在哪里？', '住在杭州'),
            'residence',
        )
        self.assertIsNone(
            relation_match('阿明喜欢什么？', '住在杭州')
        )

    def test_explicit_relation_label_can_match_without_fact_terms(self):
        self.assertTrue(
            relation_label_match('阿明住在哪里？', 'residence')
        )
        self.assertFalse(
            relation_label_match('阿明喜欢喝什么？', 'residence')
        )
        result = fact_relevance(
            '阿明住在哪里？',
            '阿明',
            '杭州',
            relation_label='residence',
        )
        self.assertTrue(result['matched'])
        self.assertEqual(result['relation'], 'residence')


if __name__ == '__main__':
    unittest.main()
