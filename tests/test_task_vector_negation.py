import tempfile
from pathlib import Path
import unittest

import torch

from scripts.probe_task_vector_negation import apply_negative_delta


class TaskVectorNegationTests(unittest.TestCase):
    def test_apply_negative_delta_requires_v3_projection_state(self):
        class Model(torch.nn.Module):
            pass

        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'adapter.pt'
            torch.save({'format': 'invalid'}, path)
            with self.assertRaises(ValueError):
                apply_negative_delta(Model(), path, 1.0)


if __name__ == '__main__':
    unittest.main()
