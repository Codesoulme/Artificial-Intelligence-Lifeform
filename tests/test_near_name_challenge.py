import unittest

from scripts.deepseek_spora_near_name_challenge import cases
from scripts.deepseek_spora_nil_write_audit import cases as previous_cases


class NearNameChallengeTests(unittest.TestCase):
    def test_negative_cases_are_new_and_labeled_for_deferral(self):
        rows = cases()
        negative = [row for row in rows if row['index'] is None]
        previous = {row['text'] for row in previous_cases()}
        self.assertEqual(len(negative), 8)
        self.assertFalse({row['text'] for row in negative} & previous)
        self.assertEqual(len({row['text'] for row in rows}), len(rows))


if __name__ == '__main__':
    unittest.main()
