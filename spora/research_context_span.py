"""Research span selector with candidate-specific full-sentence interaction."""
import math

import torch
from torch import nn


class ContextSpanSelector(nn.Module):
    def __init__(self, width, rank=32, max_span=12):
        super().__init__()
        if width < 1 or rank < 1 or max_span < 1:
            raise ValueError('Dimensions must be positive')
        self.start = nn.Linear(width, 1)
        self.end = nn.Linear(width, 1)
        self.abstain = nn.Linear(width, 1)
        self.context = nn.Linear(width, rank, bias=False)
        self.start_query = nn.Linear(width, rank, bias=False)
        self.end_query = nn.Linear(width, rank, bias=False)
        self.rank = rank
        self.max_span = max_span

    def forward(self, features, mask):
        if (features.ndim != 3 or mask.shape != features.shape[:2] or mask.dtype != torch.bool
                or not bool(mask.any(dim=1).all())):
            raise ValueError('Expected nonempty masked sequence')
        length = features.shape[1]
        pooled = (features * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        context = self.context(pooled).unsqueeze(1)
        start = self.start(features).squeeze(-1) + (self.start_query(features) * context).sum(-1) / math.sqrt(self.rank)
        end = self.end(features).squeeze(-1) + (self.end_query(features) * context).sum(-1) / math.sqrt(self.rank)
        indices = torch.arange(length, device=features.device)
        distance = indices[None, :] - indices[:, None]
        valid = ((distance >= 0) & (distance < self.max_span))[None, :, :]
        valid = valid & mask[:, :, None] & mask[:, None, :]
        spans = (start[:, :, None] + end[:, None, :]).masked_fill(~valid, -1e9)
        return torch.cat([self.abstain(pooled), spans.flatten(1)], dim=1)
