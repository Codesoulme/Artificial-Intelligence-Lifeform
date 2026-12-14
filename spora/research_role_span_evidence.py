"""Verify a proposed value independently of deciding which role may change."""

import torch
from torch import nn
from torch.nn import functional as F


class RoleSpanEvidence(nn.Module):
    """Score whether text at the proposed boundaries supplies the role's new value."""

    def __init__(self, hidden, width=48):
        super().__init__()
        self.start = nn.Linear(hidden, width)
        self.end = nn.Linear(hidden, width)
        self.context = nn.Linear(hidden, width)
        self.out = nn.Linear(width, 1)

    def forward(self, start, end, context):
        normalize = lambda x: F.layer_norm(x.float(), (x.shape[-1],))
        values = self.start(normalize(start)) + self.end(normalize(end)) + self.context(normalize(context))
        return self.out(F.gelu(values)).squeeze(-1)


def verified_role_span(span, probability, threshold):
    """An absent or unsupported span cannot become a write candidate."""
    return span if span and probability >= threshold else None
