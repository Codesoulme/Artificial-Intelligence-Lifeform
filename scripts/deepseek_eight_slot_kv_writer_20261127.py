"""Train an isolated eight-slot residual KV writer using the shared pilot pipeline."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from torch import nn
import torch.nn.functional as F

import scripts.deepseek_shared_kv_writer_20261127 as experiment

SLOTS = 8
OUT = experiment.ROOT / 'runs/research/eight-slot-kv-writer-20261127-v1'


class EightSlotResidualWriter(nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.queries = nn.Parameter(torch.zeros(layers, 2, SLOTS, 128))
        self.key_in = nn.Parameter(torch.randn(layers, 2, 128, 16) * 0.02)
        self.key_out = nn.Parameter(torch.zeros(layers, 2, 16, 128))
        self.value_in = nn.Parameter(torch.randn(layers, 2, 128, 16) * 0.02)
        self.value_out = nn.Parameter(torch.zeros(layers, 2, 16, 128))

    def forward(self, source):
        result = []
        for layer, (key, value) in enumerate(source):
            key = key[0].float()
            value = value[0].float()
            scores = torch.einsum('hnd,hsd->hsn', F.layer_norm(key, (128,)),
                                   self.queries[layer]) / 128 ** 0.5
            weights = scores.softmax(-1)
            pooled_key = torch.einsum('hsn,hnd->hsd', weights, key).unsqueeze(0)
            pooled_value = torch.einsum('hsn,hnd->hsd', weights, value).unsqueeze(0)

            def residual(tensor, down, up):
                hidden = torch.tanh(torch.einsum('bhsd,hdr->bhsr', F.layer_norm(tensor, (128,)), down))
                return torch.einsum('bhsr,hrd->bhsd', hidden, up)

            result.append((pooled_key + residual(pooled_key, self.key_in[layer], self.key_out[layer]),
                           pooled_value + residual(pooled_value, self.value_in[layer], self.value_out[layer])))
        return result


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    experiment.Writer = EightSlotResidualWriter
    experiment.OUT = OUT
    experiment.main()


if __name__ == '__main__':
    main()
