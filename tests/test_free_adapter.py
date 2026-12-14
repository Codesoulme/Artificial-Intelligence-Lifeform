import tempfile
from pathlib import Path
import unittest

import torch
from torch import nn

from spora.free_adapter import (
    FORMAT_V2,
    FORMAT_V3,
    ZeroInitLowRankLayerResidual,
    load_free_adapter_bundle,
)
from spora.research_lowrank_residual import ZeroInitLowRankLinear


class FreeAdapterTests(unittest.TestCase):
    def test_linear_residual_accepts_bias(self):
        base = nn.Linear(3, 2, bias=True)
        adapter = ZeroInitLowRankLinear(
            base,
            1,
            parameter_dtype=torch.float32,
        )
        inputs = torch.ones(1, 3)
        self.assertTrue(torch.equal(adapter(inputs), base(inputs)))

    def test_layer_residual_preserves_tuple_and_starts_as_identity(self):
        class Layer(nn.Module):
            def __init__(self):
                super().__init__()
                self.input_layernorm = nn.LayerNorm(4)
                self.attention_type = 'full_attention'

            def forward(self, hidden):
                return hidden + 1, 'cache'

        adapter = ZeroInitLowRankLayerResidual(
            Layer(),
            2,
            parameter_dtype=torch.float32,
        )
        hidden = torch.ones(1, 3, 4)
        output, cache = adapter(hidden)
        self.assertTrue(torch.equal(output, hidden + 1))
        self.assertEqual(cache, 'cache')
        self.assertEqual(adapter.attention_type, 'full_attention')

    def test_v2_bundle_loads_only_compact_layer_state(self):
        class Layer(nn.Module):
            def __init__(self):
                super().__init__()
                self.input_layernorm = nn.LayerNorm(4)

            def forward(self, hidden):
                return (hidden,)

        class Inner(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = nn.ModuleList([Layer()])

        class Base(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = Inner()
                self.lm_head = nn.Linear(4, 7, bias=False)

        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'adapter.pt'
            torch.save({
                'format': FORMAT_V2,
                'rank': 2,
                'base_sha256': 'base',
                'layer_states': {
                    '0': {
                        'down': torch.ones(2, 4),
                        'up': torch.zeros(4, 2),
                    }
                },
                'output_head_state': None,
                'prompt': 'prompt',
            }, path)
            bundle = load_free_adapter_bundle(
                Base(),
                path,
                expected_base_sha256='base',
            )
        self.assertEqual(set(bundle['layers']), {0})
        self.assertIsNone(bundle['output_head'])

    def test_v3_projection_bundle_loads(self):
        class Layer(nn.Module):
            def __init__(self):
                super().__init__()
                self.mlp = nn.Module()
                self.mlp.down_proj = nn.Linear(4, 4, bias=False)

        class Inner(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = nn.ModuleList([Layer()])

        class Base(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = Inner()
                self.lm_head = nn.Linear(4, 7, bias=False)

        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'adapter.pt'
            torch.save({
                'format': FORMAT_V3,
                'rank': 2,
                'base_sha256': 'base',
                'layer_states': {},
                'projection_states': {
                    'model.layers.0.mlp.down_proj': {
                        'down': torch.ones(2, 4),
                        'up': torch.zeros(4, 2),
                    }
                },
                'output_head_state': None,
            }, path)
            bundle = load_free_adapter_bundle(
                Base(),
                path,
                expected_base_sha256='base',
            )
        self.assertEqual(
            set(bundle['projections']),
            {'model.layers.0.mlp.down_proj'},
        )


if __name__ == '__main__':
    unittest.main()
