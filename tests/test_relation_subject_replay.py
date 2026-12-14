import unittest

from scripts.deepseek_spora_relation_subject_replay import relation_rows


class RelationSubjectReplayTests(unittest.TestCase):
    def test_subject_matches_intended_person_and_last_mention(self):
        rows = relation_rows(('甲甲', '乙乙'), (('{a}认识{b}，{b}喜欢茶。', 'b'),
                                              ('{a}喜欢茶，{b}读书。', 'a')))
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[0]['text'][rows[0]['left']:rows[0]['right']], '乙乙')
        self.assertEqual(rows[0]['left'], rows[0]['text'].rfind('乙乙'))
        self.assertEqual(rows[1]['text'][rows[1]['left']:rows[1]['right']], '甲甲')
        with self.assertRaises(ValueError):
            relation_rows(('甲甲', '甲甲'), (('{a}认识{b}', 'a'),))


if __name__ == '__main__':
    unittest.main()
