"""Bounded, query-conditioned selection of current and historical pages.

This is an opt-in research component.  It does not decide whether a request
is allowed to read memory; it only supplies differentiable weights over the
pages that the caller already made available for a memory read.
"""

import math

import torch
from torch import nn


class MemoryPageRouter(nn.Module):
    """Predict a soft page distribution from the decoder's current query state."""

    format = 'spora-memory-page-router-v1'

    def __init__(self, hidden_width, max_pages):
        super().__init__()
        if type(hidden_width) is not int or hidden_width <= 0:
            raise ValueError('Hidden width must be a positive integer')
        if type(max_pages) is not int or max_pages < 1:
            raise ValueError('At least one page is required')
        self.hidden_width = hidden_width
        self.max_pages = max_pages
        self.projection = nn.Linear(hidden_width, max_pages)
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)
        self.last_logits = None

    def forward(self, hidden, page_count=None):
        if not isinstance(hidden, torch.Tensor) or hidden.ndim != 2:
            raise ValueError('Router input must have shape [batch, hidden_width]')
        if hidden.shape[-1] != self.hidden_width or not hidden.is_floating_point():
            raise ValueError('Router input width or dtype is invalid')
        if page_count is None:
            page_count = self.max_pages
        if type(page_count) is not int or not 1 <= page_count <= self.max_pages:
            raise ValueError('Page count is outside the router capacity')
        logits = self.projection(hidden)[:, :page_count]
        self.last_logits = logits
        return logits.softmax(-1)

    def config_dict(self):
        return {'format': self.format, 'hidden_width': self.hidden_width,
                'max_pages': self.max_pages}

    def validate(self):
        if any(not math.isfinite(float(value)) for parameter in self.parameters()
               for value in parameter.detach().float().flatten()):
            raise ValueError('Router contains a nonfinite parameter')
