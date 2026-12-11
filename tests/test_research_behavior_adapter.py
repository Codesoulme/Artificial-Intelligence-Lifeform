from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest

import torch
from torch import nn

from spora.research_behavior_adapter import (
    behavior_category, load_residual_delta, using_behavior_residual,
)


class BehaviorAdapterTests(unittest.TestCase):
    def test_behavior_routing_is_high_precision(self):
        self.assertEqual(behavior_category('你是人类还是人工智能模型？'), 'identity')
        self.assertEqual(behavior_category('请用三个简短要点说明原因。'), 'numbered_list')
        self.assertEqual(behavior_category('会议现在几点？只回答时间。'), 'time_surface')
        self.assertIsNone(behavior_category('现在什么时间和地点？'))
        self.assertIsNone(behavior_category('你好，请介绍一下自己。'))

    def test_delta_is_applied_and_restored(self):
        block = SimpleNamespace(
            down=nn.Linear(4, 2, bias=False),
            up=nn.Linear(2, 4, bias=False),
        )
        delta = {
            'layer22.down.weight': torch.ones_like(block.down.weight) * .1,
            'layer22.up.weight': torch.ones_like(block.up.weight) * .1,
        }
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'delta.pt'
            torch.save(delta, path)
            loaded = load_residual_delta(path, {22: block})
        down_before = block.down.weight.detach().clone()
        up_before = block.up.weight.detach().clone()
        with using_behavior_residual({22: block}, loaded):
            self.assertTrue(torch.allclose(block.down.weight, down_before + .1))
            self.assertTrue(torch.allclose(block.up.weight, up_before + .1))
        self.assertTrue(torch.allclose(block.down.weight, down_before))
        self.assertTrue(torch.allclose(block.up.weight, up_before))


if __name__ == '__main__':
    unittest.main()
