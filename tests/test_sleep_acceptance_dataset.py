import re
import unittest

from scripts.build_spora_sleep_acceptance import build_dataset


class SleepAcceptanceDatasetTests(unittest.TestCase):
    def test_dataset_has_60_scenarios_300_checked_unique_turns(self):
        dataset = build_dataset()
        scenarios = dataset['scenarios']
        turns = [
            turn
            for scenario in scenarios
            for turn in scenario['turns']
        ]
        self.assertEqual(len(scenarios), 60)
        self.assertEqual(len(turns), 300)
        self.assertEqual(len({scenario['name'] for scenario in scenarios}), 60)
        self.assertEqual(len({turn['id'] for turn in turns}), 300)
        self.assertTrue(all(turn['required'] or turn['forbidden'] for turn in turns))
        for turn in turns:
            for pattern in (*turn['required'], *turn['forbidden']):
                re.compile(pattern)


if __name__ == '__main__':
    unittest.main()
