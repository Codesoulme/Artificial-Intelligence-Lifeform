"""Research-only temporal branches for a memory-gated Qwen residual."""

import torch
from torch import nn
from torch.nn import functional as F

from .pretrained_attention import SPORAPretrainedBlock


class TemporalMemoryResidualBlock(nn.Module):
    """A memory-only residual with separate current and history output maps.

    The pretrained block remains the carrier. The new path is inactive without
    a memory snapshot, and memory slot zero selects the current branch while
    later slots select the historical branch. This is deliberately kept out of
    the durable checkpoint loader until a controlled experiment passes.
    """

    attention_type = 'full_attention'

    def __init__(self, source, rank=8, *, memory_context=None):
        super().__init__()
        if not isinstance(source, SPORAPretrainedBlock):
            raise ValueError('Expected a Qwen-compatible SPORA block')
        if type(rank) is not int or not 1 <= rank <= source.hidden_size:
            raise ValueError('Residual rank is outside the hidden width')
        if memory_context is None:
            raise ValueError('A memory context is required')
        self.base = source.requires_grad_(False).eval()
        self.hidden_size = source.hidden_size
        self.rank = rank
        self.memory_context = memory_context
        reference = source.self_attn.qkv.weight
        self.down = nn.Linear(self.hidden_size, rank, bias=False,
                              device=reference.device, dtype=torch.float32)
        self.up_current = nn.Linear(rank, self.hidden_size, bias=False,
                                    device=reference.device, dtype=torch.float32)
        self.up_history = nn.Linear(rank, self.hidden_size, bias=False,
                                    device=reference.device, dtype=torch.float32)
        nn.init.normal_(self.down.weight, mean=0., std=0.02)
        nn.init.zeros_(self.up_current.weight)
        nn.init.zeros_(self.up_history.weight)

    def forward(self, *args, **kwargs):
        output = self.base(*args, **kwargs)
        snapshot = self.memory_context.get()
        if snapshot is None:
            return output
        hidden = output[0] if isinstance(output, tuple) else output
        read_mask = snapshot[2]
        slots = snapshot[3]
        if slots is None:
            slots = torch.zeros(hidden.shape[0], dtype=torch.long, device=hidden.device)
        slots = slots.to(device=hidden.device).expand(hidden.shape[0])
        features = F.gelu(self.down(hidden.to(self.down.weight.dtype)))
        current = self.up_current(features)
        history = self.up_history(features)
        residual = torch.where((slots > 0)[:, None, None], history, current)
        updated = hidden + residual.to(dtype=hidden.dtype)
        if read_mask is not None:
            updated = torch.where(read_mask.to(hidden.device)[:, None, None], updated, hidden)
        if isinstance(output, tuple):
            return (updated, *output[1:])
        return updated

    def residual_norm(self):
        down = self.down.weight.detach().float().norm()
        current = self.up_current.weight.detach().float().norm()
        history = self.up_history.weight.detach().float().norm()
        return float((down * (current + history)).item())


class ContinuousTimeMemoryResidualBlock(nn.Module):
    """A shared residual whose rank features receive a continuous slot gate."""

    attention_type = 'full_attention'

    def __init__(self, source, rank=8, *, memory_context=None):
        super().__init__()
        if not isinstance(source, SPORAPretrainedBlock):
            raise ValueError('Expected a Qwen-compatible SPORA block')
        if type(rank) is not int or not 1 <= rank <= source.hidden_size:
            raise ValueError('Residual rank is outside the hidden width')
        if memory_context is None:
            raise ValueError('A memory context is required')
        self.base = source.requires_grad_(False).eval()
        self.hidden_size = source.hidden_size
        self.rank = rank
        self.memory_context = memory_context
        reference = source.self_attn.qkv.weight
        self.down = nn.Linear(self.hidden_size, rank, bias=False,
                              device=reference.device, dtype=torch.float32)
        self.up = nn.Linear(rank, self.hidden_size, bias=False,
                            device=reference.device, dtype=torch.float32)
        self.time_gate = nn.Linear(2, rank, bias=True,
                                   device=reference.device, dtype=torch.float32)
        nn.init.normal_(self.down.weight, mean=0., std=0.02)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.time_gate.weight)
        nn.init.zeros_(self.time_gate.bias)

    def forward(self, *args, **kwargs):
        output = self.base(*args, **kwargs)
        snapshot = self.memory_context.get()
        if snapshot is None:
            return output
        hidden = output[0] if isinstance(output, tuple) else output
        read_mask = snapshot[2]
        slots = snapshot[3]
        if slots is None:
            slots = torch.zeros(hidden.shape[0], dtype=torch.long, device=hidden.device)
        slots = slots.to(device=hidden.device).expand(hidden.shape[0]).float()
        time_features = torch.stack((torch.ones_like(slots), torch.log1p(slots)), dim=-1)
        modulation = 1. + .5 * torch.tanh(self.time_gate(time_features))
        features = F.gelu(self.down(hidden.to(self.down.weight.dtype))) * modulation[:, None, :]
        residual = self.up(features)
        updated = hidden + residual.to(dtype=hidden.dtype)
        if read_mask is not None:
            updated = torch.where(read_mask.to(hidden.device)[:, None, None], updated, hidden)
        if isinstance(output, tuple):
            return (updated, *output[1:])
        return updated

    def residual_norm(self):
        return float((self.down.weight.detach().float().norm()
                      * self.up.weight.detach().float().norm()).item())
