import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SUBSET = ROOT / 'data/oasst1-reviewed-open-chat-v1-20261212.json'


class ReviewedOASST1SubsetTests(unittest.TestCase):
    def test_generated_subset_is_complete_and_provenance_bound(self):
        data = json.loads(SUBSET.read_text(encoding='utf-8'))
        self.assertEqual(data['status'], 'limited_subset_approved_for_research_sft')
        self.assertEqual(data['counts']['selected_paths'], 9)
        self.assertEqual(data['counts']['source_trees'], 9)
        self.assertEqual(data['counts']['assistant_targets'], 10)
        self.assertEqual(len(data['selected_rows']), 9)
        self.assertEqual(sum(len(path) for path in data['training']), 10)
        self.assertEqual(len({row['group'] for row in data['selected_rows']}), 9)
        self.assertIn('Apache-2.0', data['declared_license'])
        self.assertTrue(all(row['review_reason'] for row in data['selected_rows']))
        self.assertTrue(all(len(turn) == 2 for path in data['training'] for turn in path))


if __name__ == '__main__':
    unittest.main()
