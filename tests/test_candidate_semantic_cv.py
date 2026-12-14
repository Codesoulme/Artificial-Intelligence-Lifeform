import unittest

import torch

from scripts.evaluate_candidate_semantic_ranker import (
    category_cross_validate,
    cross_validate,
)


class CandidateSemanticCrossValidationTests(unittest.TestCase):
    def test_cross_validation_uses_disjoint_experience_folds(self):
        rows = [
            {
                'experience_id': name,
                'question': '问题',
                'candidates': ['chosen', 'rejected'],
                'selected': 0,
            }
            for name in ('a', 'b', 'c', 'd', 'e', 'f')
        ]
        embeddings = {
            row['experience_id']: torch.tensor([
                [1.0, 0.0],
                [0.0, 1.0],
            ])
            for row in rows
        }
        pairs = [
            {
                'experience_id': row['experience_id'],
                'selected_index': 0,
                'rejected_index': 1,
            }
            for row in rows
        ]
        report = cross_validate(rows, pairs, embeddings, 3)
        self.assertEqual(report['events'], len(rows))
        self.assertEqual(report['correct'], len(rows))
        self.assertEqual(report['accuracy'], 1.0)

    def test_category_cross_validation_uses_same_category_pairs(self):
        rows = [
            {
                'experience_id': name,
                'question': '问题',
                'candidates': ['chosen', 'rejected'],
                'selected': 0,
            }
            for name in ('a', 'b', 'c', 'd')
        ]
        embeddings = {
            row['experience_id']: torch.tensor([
                [1.0, 0.0],
                [0.0, 1.0],
            ])
            for row in rows
        }
        pairs = [
            {
                'experience_id': row['experience_id'],
                'selected_index': 0,
                'rejected_index': 1,
            }
            for row in rows
        ]
        report = category_cross_validate(
            rows,
            pairs,
            embeddings,
            {'a': 'x', 'b': 'x', 'c': 'y', 'd': 'y'},
        )
        self.assertEqual(report['events'], 4)
        self.assertEqual(report['accuracy'], 1.0)
        self.assertEqual(set(report['categories']), {'x', 'y'})


if __name__ == '__main__':
    unittest.main()
