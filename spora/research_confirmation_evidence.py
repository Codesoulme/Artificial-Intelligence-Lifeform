"""Read candidate-specific confirmation from the current user's hidden states."""

import torch
from torch import nn

from spora.research_event_link import EventLinkHead


class ConfirmationEvidence(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        size = 48
        self.candidate = nn.Linear(width + 2, size)
        self.tokens = nn.Linear(width, size)
        self.null = nn.Linear(size, 1)
        self.verdict = nn.Sequential(nn.LayerNorm(2 * size), nn.Linear(2 * size, size), nn.GELU(), nn.Linear(size, 3))

    def forward(self, state, candidate, order, present):
        query = self.candidate(torch.cat((candidate, order), dim=-1))
        tokens = self.tokens(state)
        read, _ = EventLinkHead.point(tokens, present, query, self.null)
        return self.verdict(torch.cat((query, read), dim=-1))
