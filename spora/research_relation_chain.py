"""Learn directed mention bindings and compose two fast-weight reads."""

import torch
from torch import nn
from torch.nn import functional as F

from .research_ttt_ntp import LowRankFastWeight


class RelationBinding(nn.Module):
    def __init__(self, hidden, width=64):
        super().__init__()
        self.subject = nn.Linear(hidden, width)
        self.object = nn.Linear(hidden, width)
        self.score = nn.Sequential(nn.Linear(3 * width + 4, width), nn.GELU(), nn.Linear(width, 1))

    def forward(self, subjects, objects, position):
        left = self.subject(F.layer_norm(subjects.float(), subjects.shape[-1:]))[:, :, None]
        right = self.object(F.layer_norm(objects.float(), objects.shape[-1:]))[:, None, :]
        combined = torch.cat((left.expand_as(left * right), right.expand_as(left * right),
                              left * right, position.float()), dim=-1)
        return self.score(combined).squeeze(-1)


def encode_associations(keys, targets, ridge=1e-4):
    keys = F.normalize(keys.float(), dim=-1)
    gram = keys @ keys.T
    regularizer = torch.eye(len(keys), device=keys.device, dtype=keys.dtype) * ridge
    return LowRankFastWeight(keys, torch.linalg.solve(gram + regularizer, targets.float()))


def chain_read(first, second, key, *, confidence=0.1):
    """Read an intermediate vector, then use it directly as the next query."""
    if first is None or second is None:
        return None, None
    intermediate = first.read(F.normalize(key.float(), dim=-1))
    if float(intermediate.norm()) < confidence:
        return intermediate, None
    value = second.read(F.normalize(intermediate, dim=-1))
    return intermediate, value if float(value.norm()) >= confidence else None
