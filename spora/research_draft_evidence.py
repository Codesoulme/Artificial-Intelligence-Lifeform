"""Eligibility and recency for evidence attached to an open draft."""

import torch
from torch import nn


class DraftEvidenceSelector(nn.Module):
    """Score whether each earlier user turn states an operative draft decision."""

    def __init__(self, turn_width, width=48):
        super().__init__()
        self.evidence = nn.Sequential(nn.LayerNorm(turn_width), nn.Linear(turn_width, width), nn.GELU())
        self.binding = nn.Linear(2, width, bias=False)
        self.logit = nn.Linear(width, 1)

    def forward(self, turns, bindings):
        return self.logit(self.evidence(turns.float()) + self.binding(bindings.float())).squeeze(-1)


def select_evidence(logits, threshold, *, latest):
    """Choose the last eligible turn or strongest eligible turn, with -1 for none."""
    eligible = logits.sigmoid().ge(threshold)
    if latest:
        rank = torch.arange(logits.shape[-1], device=logits.device).expand_as(logits)
    else:
        rank = logits
    masked = rank.masked_fill(~eligible, -1 if latest else -torch.inf)
    return torch.where(eligible.any(dim=-1), masked.argmax(dim=-1), -1)
