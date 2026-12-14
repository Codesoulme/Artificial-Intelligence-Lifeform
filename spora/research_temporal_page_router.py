"""A nonlinear, query-conditioned router for bounded temporal memory pages."""

import math

import torch
from torch import nn


class TemporalPageRouter(nn.Module):
    """Map the decoder query state to a fixed number of temporal pages."""

    format = 'spora-temporal-page-router-v1'
    expects_sequence = True

    def __init__(self, hidden_width, max_pages, bottleneck=256):
        super().__init__()
        if (type(hidden_width) is not int or hidden_width <= 0
                or type(max_pages) is not int or max_pages < 1
                or type(bottleneck) is not int or bottleneck < 1):
            raise ValueError('Router dimensions must be positive integers')
        self.hidden_width = hidden_width
        self.max_pages = max_pages
        self.bottleneck = bottleneck
        self.normalization = nn.LayerNorm(hidden_width)
        self.pool_score = nn.Linear(hidden_width, 1)
        self.projection = nn.Linear(hidden_width, bottleneck)
        self.output = nn.Linear(bottleneck, max_pages)
        nn.init.zeros_(self.pool_score.weight)
        nn.init.zeros_(self.pool_score.bias)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        self.last_logits = None

    def forward(self, hidden, page_count=None):
        if (not isinstance(hidden, torch.Tensor) or hidden.ndim not in (2, 3)
                or hidden.shape[-1] != self.hidden_width or not hidden.is_floating_point()):
            raise ValueError('Router input must have shape [batch, hidden_width] or [batch, sequence, hidden_width]')
        if page_count is None:
            page_count = self.max_pages
        if type(page_count) is not int or not 1 <= page_count <= self.max_pages:
            raise ValueError('Page count is outside router capacity')
        normalized = self.normalization(hidden)
        if normalized.ndim == 3:
            scores = self.pool_score(normalized).squeeze(-1)
            weights = scores.softmax(dim=1)
            normalized = (normalized * weights.unsqueeze(-1)).sum(dim=1)
        features = torch.nn.functional.silu(self.projection(normalized))
        logits = self.output(features)[:, :page_count]
        if not bool(torch.isfinite(logits).all()):
            raise ValueError('Router produced nonfinite scores')
        self.last_logits = logits
        return logits.softmax(-1)

    def config_dict(self):
        return {'format': self.format, 'hidden_width': self.hidden_width,
                'max_pages': self.max_pages, 'bottleneck': self.bottleneck}

    def validate(self):
        if any(not math.isfinite(float(value)) for parameter in self.parameters()
               for value in parameter.detach().float().flatten()):
            raise ValueError('Router contains a nonfinite parameter')
