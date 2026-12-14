"""Research-only attention over ordered semantic vectors during generation."""
from contextlib import contextmanager
from contextvars import ContextVar
import math

import torch
from torch import nn
from torch.nn import functional as F
from .research_adaptive_semantic_head import AdaptiveSemanticHead


_SEQUENCE = ContextVar('spora_attentive_semantic_sequence', default=None)


@contextmanager
def use_attentive_slots(slots, mask=None):
    if not isinstance(slots, torch.Tensor) or slots.ndim not in (2, 3) or not slots.is_floating_point():
        raise ValueError('Expected [slots, width] or [batch, slots, width]')
    if slots.ndim == 2:
        slots = slots.unsqueeze(0)
    if not slots.shape[0] or not slots.shape[1] or not bool(torch.isfinite(slots).all()):
        raise ValueError('Slots must be nonempty and finite')
    if mask is None:
        mask = torch.ones(slots.shape[:2], dtype=torch.bool, device=slots.device)
    if (not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool or mask.shape != slots.shape[:2]
            or not bool(mask.any(dim=-1).all())):
        raise ValueError('Every slot batch must have a nonempty boolean mask')
    if _SEQUENCE.get() is not None:
        raise ValueError('Nested attentive slots are not supported')
    token = _SEQUENCE.set((slots.detach(), mask.detach()))
    try:
        yield
    finally:
        _SEQUENCE.reset(token)


class AttentiveSemanticHead(AdaptiveSemanticHead):
    """Use decoder state to attend to slots, without a supplied output index."""

    def __init__(self, base, rank=32, gain=32., max_slots=4, count_aware=False):
        super().__init__(base, rank=rank, gain=gain)
        if type(max_slots) is not int or max_slots < 1:
            raise ValueError('Maximum slot count must be positive')
        self.max_slots = max_slots
        self.query = nn.Linear(base.in_features, rank, bias=False)
        self.key = nn.Linear(base.in_features, rank, bias=False)
        self.slot_positions = nn.Parameter(torch.randn(max_slots, rank) * 0.02)
        self.count_gate = nn.Linear(1, 2, bias=False) if count_aware else None
        if self.count_gate is not None:
            nn.init.zeros_(self.count_gate.weight)

    def read(self, hidden, slots, mask, *, detach_slots=True):
        if (hidden.ndim != 3 or slots.ndim != 3 or hidden.shape[-1] != self.base.in_features
                or slots.shape[-1] != self.base.in_features or slots.shape[1] > self.max_slots
                or slots.shape[0] not in (1, hidden.shape[0]) or mask.shape != slots.shape[:2]
                or mask.dtype != torch.bool or not bool(mask.any(dim=-1).all())):
            raise ValueError('Invalid attentive slot dimensions or mask')
        slots = (slots.detach() if detach_slots else slots).to(device=hidden.device, dtype=torch.float32)
        mask = mask.to(hidden.device)
        query = self.query(self.norm(hidden.float()))
        keys = self.key(F.normalize(slots, dim=-1)) + self.slot_positions[:slots.shape[1]]
        logits = query @ keys.transpose(-1, -2) / math.sqrt(keys.shape[-1])
        weights = logits.masked_fill(~mask[:, None, :], float('-inf')).softmax(dim=-1)
        return weights @ slots

    def adjusted_sequence(self, hidden, slots, mask, *, detach_slots=True):
        read = self.read(hidden, slots, mask, detach_slots=detach_slots)
        if self.count_gate is None:
            return self.adjusted(hidden, read, detach_slot=False)
        gates = torch.sigmoid(self.control_logits(hidden, mask))
        return hidden.float() + self.gain * gates[..., :1] * read + gates[..., 1:] * self.stop

    def control_logits(self, hidden, mask):
        logits = self.gates(torch.tanh(self.down(self.norm(hidden.float()))))
        if self.count_gate is not None:
            count = (mask.to(device=hidden.device).sum(-1, keepdim=True).float() - 1).unsqueeze(1)
            logits = logits + self.count_gate(count)
        return logits

    def forward(self, hidden):
        active = _SEQUENCE.get()
        if active is None:
            return self.base(hidden)
        slots, mask = active
        return self.base(self.adjusted_sequence(hidden, slots, mask).to(hidden.dtype))
