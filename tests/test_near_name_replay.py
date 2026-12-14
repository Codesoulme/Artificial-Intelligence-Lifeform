import unittest

from scripts.deepseek_spora_near_name_replay import paired_rows


class NearNameReplayTests(unittest.TestCase):
    def test_pairs_have_distinct_exact_offsets(self):
        rows = paired_rows(('小竹',), ('我记得{name}喜欢茶。',))
        self.assertEqual([row['text'][row['left']:row['right']] for row in rows], ['小竹', '小竹竹'])
        self.assertEqual([row['pair_kind'] for row in rows], ['base', 'extended'])
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            paired_rows(('小竹', '小竹'), ('{name}喜欢茶。',))

    def test_diverse_held_variants_have_distinct_offsets(self):
        rows = paired_rows(('小舟',), ('听说{name}喜欢茶。',), diverse=True, held_variants=True)
        self.assertEqual(len(rows), 6)
        self.assertEqual([row['text'][row['left']:row['right']] for row in rows],
                         ['小舟', '小舟舟', '小舟晴', '小舟宁', '林小舟', '小雨舟'])


if __name__ == '__main__':
    unittest.main()
