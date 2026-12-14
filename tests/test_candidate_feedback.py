import unittest

from spora.candidate_feedback import (
    parse_candidate_command,
    parse_candidate_selection,
)


class CandidateFeedbackTests(unittest.TestCase):
    def test_explicit_chinese_and_digit_selection(self):
        self.assertEqual(parse_candidate_selection('选第 2 个。', 4), 1)
        self.assertEqual(parse_candidate_selection('我选第三项。', 4), 2)
        self.assertEqual(parse_candidate_selection('保留4号。', 4), 3)
        self.assertEqual(parse_candidate_selection('/choose 2', 4), 1)

    def test_ordinary_numbers_and_out_of_range_are_not_selection(self):
        self.assertIsNone(parse_candidate_selection('三个苹果还剩几个？', 4))
        self.assertIsNone(parse_candidate_selection('选第 5 个。', 4))

    def test_explicit_command_preserves_rationale(self):
        self.assertEqual(
            parse_candidate_command('/choose 2 更像直接回答', 4),
            {
                'index': 1,
                'rationale': '更像直接回答',
            },
        )
        self.assertIsNone(parse_candidate_command('选第 2 个', 4))


if __name__ == '__main__':
    unittest.main()
