import unittest

from scripts.audit_spora_reason_factors import check_numbers, measure, rows, score, substitute


class FactorTests(unittest.TestCase):
    def setUp(self):
        self.a, _, self.b = list(rows())[:3]

    def test_complementary_edits(self):
        self.assertEqual(substitute([1, 2, 3, 4], [5, 2, 7, 4], ((0,), (2,))),
                         {'operand': [5, 2, 3, 4], 'sum': [1, 2, 7, 4]})

    def test_reject_incomplete_overlapping_or_boundary_edits(self):
        for masks in [((0,), ()), ((0, 1), (1,)), ((1,), (2,)), ((0,), (2,))]:
            with self.subTest(masks=masks), self.assertRaises(ValueError):
                substitute([1, 2, 3], [5, 7, 3], masks)
        with self.assertRaises(ValueError):
            substitute([1, 2], [5, 7], ((0,), (1,)))
        with self.assertRaises(ValueError):
            substitute([1, 2, 3], [5, 7], ((0,), (1,)))

    def test_check_both_mentions(self):
        self.assertEqual(check_numbers('13 28 13+28=37 37', 13, 28, 37), '# # #+#=# #')
        with self.assertRaises(ValueError):
            check_numbers('13 24 13+28=37 37', 13, 28, 37)

    def test_box_matches_inserted_sum_even_if_equation_wrong(self):
        result = measure(r'13\text{a} + 24 = 41', 41, self.a, self.b, 'sum')
        for key in ('original_inputs', 'bad_sum', 'matches_stated', 'donor'):
            self.assertTrue(result[key])
        for key in ('correct', 'box_conflict', 'matches_calculated', 'input_conflict'):
            self.assertFalse(result[key])

    def test_box_contradicts_valid_equation(self):
        result = measure('13 + 28 = 41', 37, self.a, self.b, 'operand')
        for key in ('donor_inputs', 'input_conflict', 'correct', 'matches_stated', 'box_conflict'):
            self.assertTrue(result[key])
        self.assertFalse(result['bad_sum'])

    def test_missing_or_ambiguous(self):
        for text in ('none', '13+24=37 13+28=41'):
            result = measure(text, None, self.a, self.b, 'sum')
            self.assertTrue(result['missing'] and result['no_unique_equation'])
            self.assertFalse(result['correct'] or result['donor'] or result['bad_sum'])

    def test_strict_pairing_and_truncation(self):
        class Tokenizer:
            eos_token_id = '!'
            def decode(self, seq, **kwargs):
                return ''.join(seq)

        seqs = [[rf"\boxed{{{row['expected']}}}", '!'] for row in list(rows())[:8]]
        for i in (4, 6, 7):
            seqs[i].pop()
        result = score({'replay': seqs}, Tokenizer())['replay']
        self.assertEqual(result['all']['missing'], 3)
        self.assertEqual(result['strict']['missing'], 1)
        self.assertEqual(result['strict']['correct'], 5)
        with self.assertRaises(ValueError):
            score({'replay': seqs[:-1]}, Tokenizer())
