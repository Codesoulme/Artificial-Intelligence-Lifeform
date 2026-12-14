import unittest

from scripts.deepseek_spora_consensus_reviewed_dialogue_audit import rows_from_review


class ConsensusReviewedDialogueTests(unittest.TestCase):
    def test_review_rows_preserve_single_span_and_abstention_groups(self):
        rows = rows_from_review([
            {'text': '小林喜欢茶。', 'reviewed_group': 'single', 'subject': '小林'},
            {'text': '有人喜欢茶。', 'reviewed_group': 'none', 'subject': None},
            {'text': '小林和小梅喜欢茶。', 'reviewed_group': 'multiple', 'subject': None},
        ])
        self.assertEqual((rows[0]['left'], rows[0]['right']), (0, 2))
        self.assertEqual(rows[1]['label'], None)
        self.assertEqual(rows[2]['spans'], [])


if __name__ == '__main__':
    unittest.main()
