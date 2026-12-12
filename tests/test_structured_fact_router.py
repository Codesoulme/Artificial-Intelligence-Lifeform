import unittest

from spora.structured_fact_router import (
    best_stored_fact,
    compact_fact,
    fact_relation,
    fact_match_score,
    render_fact_answer,
    remember_fact,
)


class StructuredFactRouterTests(unittest.TestCase):
    def test_explicit_remember_command_extracts_short_fact(self):
        self.assertEqual(
            remember_fact('记住：我对花生过敏。'),
            '我对花生过敏',
        )
        self.assertEqual(
            remember_fact('/记住 我的搬家日期是周六'),
            '我的搬家日期是周六',
        )
        self.assertIsNone(remember_fact('我对花生过敏。'))

    def test_related_question_selects_the_best_stored_fact(self):
        relations = {
            (0, fact_relation('我:过敏')): 2,
            (0, fact_relation('我:住址')): 3,
        }
        match = best_stored_fact('你还记得我对什么过敏吗？', relations)
        self.assertIsNotNone(match)
        self.assertEqual(match['slot'], 2)
        self.assertEqual(match['memory_key'], '我:过敏')
        self.assertGreater(
            fact_match_score('我对什么过敏', '我对花生过敏'),
            fact_match_score('我对什么过敏', '我住在苏州'),
        )

    def test_first_person_facts_are_split_into_compact_lanes(self):
        allergy = compact_fact('我对花生过敏')
        self.assertEqual(allergy['memory_key'], '我:过敏')
        self.assertEqual(allergy['value_text'], '花生')
        residence = compact_fact('我住在苏州')
        self.assertEqual(residence['memory_key'], '我:住址')
        self.assertEqual(residence['value_text'], '苏州')
        birthday = compact_fact('我的生日是九月十日')
        self.assertEqual(birthday['memory_key'], '我:生日')
        self.assertEqual(birthday['value_text'], '九月十日')
        self.assertEqual(
            compact_fact('我对花生不过敏')['memory_key'],
            '我:过敏',
        )
        self.assertEqual(
            render_fact_answer('我:过敏', '花生'),
            '你对花生过敏。',
        )
        self.assertEqual(
            render_fact_answer('我:过敏', '花生不过敏'),
            '你对花生不过敏。',
        )

    def test_unrelated_question_abstains(self):
        relations = {(0, fact_relation('我:过敏')): 2}
        self.assertIsNone(best_stored_fact('为什么天空是蓝色的？', relations))


if __name__ == '__main__':
    unittest.main()
