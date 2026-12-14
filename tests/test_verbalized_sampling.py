import unittest

from spora.verbalized_sampling import (
    parse_verbalized_candidates,
    verbalized_sampling_prompt,
)


class VerbalizedSamplingTests(unittest.TestCase):
    def test_prompt_names_question_and_count_without_assigning_identity(self):
        prompt = verbalized_sampling_prompt('你现在感觉如何？', 4)
        self.assertIn('4个回答', prompt)
        self.assertIn('你现在感觉如何？', prompt)
        self.assertNotIn('助手', prompt)

    def test_parser_reads_probability_labeled_lines(self):
        text = (
            '候选1｜概率=0.40｜我感到平静。\n'
            '候选2｜概率=0.30｜我有点混乱。\n'
            '候选3｜概率=0.20｜我先整理一下。\n'
            '候选4｜概率=0.10｜这很难说。'
        )
        self.assertEqual(
            parse_verbalized_candidates(text, 4),
            [
                '我感到平静。',
                '我有点混乱。',
                '我先整理一下。',
                '这很难说。',
            ],
        )

    def test_parser_deduplicates_and_accepts_json(self):
        text = '["相同", "相同", "不同"]'
        self.assertEqual(
            parse_verbalized_candidates(text, 4),
            ['相同', '不同'],
        )

    def test_parser_falls_back_to_paragraphs(self):
        text = '第一段回答。\n\n第二段回答。'
        self.assertEqual(
            parse_verbalized_candidates(text, 4),
            ['第一段回答。', '第二段回答。'],
        )


if __name__ == '__main__':
    unittest.main()
