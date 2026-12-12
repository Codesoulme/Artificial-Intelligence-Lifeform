import unittest

from spora.research_constraint_family_tagger import decode_family_spans


class FamilyTaggerTests(unittest.TestCase):
    def test_decode_bio_spans(self):
        self.assertEqual(
            decode_family_spans(['B-numbered', 'I-numbered', 'O', 'B-ends']),
            [('numbered', 0, 1), ('ends', 3, 3)],
        )


if __name__ == '__main__':
    unittest.main()
