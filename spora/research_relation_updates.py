"""Commit individual relation updates to two banks without replaying dialogue text."""

import torch
from torch import nn
from torch.nn import functional as F

from .research_relation_chain import encode_associations


class RelationTurnGate(nn.Module):
    def __init__(self, hidden, width=48):
        super().__init__()
        self.classifier = nn.Sequential(nn.LayerNorm(2 * hidden), nn.Linear(2 * hidden, width),
                                        nn.GELU(), nn.Linear(width, 3))

    def forward(self, features, admissible):
        return self.classifier(features.float()).masked_fill(~admissible, -torch.inf)


def revise_associations(state, keys, targets, slots, *, ridge=1e-4):
    """Preserve untouched desired values in the bank's exact write coordinates."""
    keys = F.normalize(keys.float(), dim=-1)
    if state is None:
        desired = targets.new_zeros(len(keys), targets.shape[-1])
    else:
        if state.keys.shape != keys.shape or not torch.allclose(state.keys, keys):
            raise ValueError('A revision must use the original semantic key basis')
        gram = state.keys @ state.keys.T
        desired = gram @ state.values + ridge * state.values
    desired = desired.index_copy(0, slots, targets)
    return encode_associations(keys, desired, ridge=ridge)
