import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from spora.research_constraint_operation_router import (
    ConstraintOperationModel,
    ConstraintOperationRouter,
    save_constraint_operation_router,
)


class ConstraintOperationRouterTests(unittest.TestCase):
    def test_router_artifact_round_trip(self):
        model = ConstraintOperationModel(3)
        with torch.no_grad():
            model.projection.weight.zero_()
            model.projection.bias.zero_()
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'router.pt'
            save_constraint_operation_router(
                path,
                model,
                thresholds=(.5,) * 14,
                margins=(.1,) * 14,
                embedding_sha256='a' * 64,
                exemplar_features=torch.eye(3),
                exemplar_labels=torch.zeros(3, dtype=torch.long),
                exemplar_weight=0.,
                feature_bins=0,
            )
            restored = ConstraintOperationRouter.load(path)
            self.assertEqual(len(restored.thresholds), 14)


if __name__ == '__main__':
    unittest.main()
