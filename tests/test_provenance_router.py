import tempfile
from pathlib import Path
import unittest

import torch

from spora.provenance_router import (
    ProvenanceQuestionRouter,
    hashed_features,
)


class ProvenanceRouterTests(unittest.TestCase):
    def test_features_are_bounded_and_deterministic(self):
        first = hashed_features('底座权重从哪里来？', 128)
        second = hashed_features('底座权重从哪里来？', 128)
        self.assertTrue(torch.equal(first, second))
        self.assertAlmostEqual(float(first.norm()), 1.0, places=5)

    def test_router_round_trips(self):
        router = ProvenanceQuestionRouter(
            torch.ones(16),
            torch.tensor([-2.0]),
            16,
            0.5,
        )
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'router.json'
            router.save(path)
            loaded = ProvenanceQuestionRouter.load(path)
        self.assertEqual(loaded.dimensions, 16)
        self.assertEqual(
            loaded.predict('测试问题'),
            router.predict('测试问题'),
        )


if __name__ == '__main__':
    unittest.main()
