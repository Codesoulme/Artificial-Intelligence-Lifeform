import unittest

import torch

from spora.candidate_semantic import (
    answer_mean_embedding,
    direction_scores,
    prototype_direction,
)


class CandidateSemanticTests(unittest.TestCase):
    def test_answer_embedding_uses_answer_tokens_only(self):
        hidden = torch.tensor([
            [10.0, 0.0],
            [1.0, 0.0],
            [0.0, 2.0],
        ])
        embedding = answer_mean_embedding(hidden, 1, 2)
        self.assertGreater(float(embedding[1]), 0)
        self.assertLess(float(embedding[0]), 1)

    def test_prototype_direction_prefers_chosen_direction(self):
        chosen = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
        rejected = torch.tensor([[0.0, 1.0], [0.0, 1.0]])
        direction = prototype_direction(chosen, rejected)
        scores = direction_scores(
            direction,
            torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        )
        self.assertGreater(float(scores[0]), float(scores[1]))


if __name__ == '__main__':
    unittest.main()
