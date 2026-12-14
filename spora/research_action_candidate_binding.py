"""Keep action evidence and candidate names separate until the decision."""

import torch
from torch import nn


class CandidateActionBinding(nn.Module):
    def __init__(self, width, hidden=28):
        super().__init__()
        self.evidence = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, hidden),
                                      nn.GELU(), nn.Linear(hidden, 1))
        self.action_query = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, hidden), nn.GELU())
        self.name_key = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, hidden), nn.GELU())
        self.link = nn.Sequential(nn.Linear(3 * hidden + 2, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, clauses, mentions, relation):
        evidence = self.evidence(clauses).squeeze(-1)
        query = self.action_query(clauses)[:, :, None, :]
        key = self.name_key(mentions)[:, None, :, :]
        combined = torch.cat((query.expand(-1, -1, key.shape[2], -1),
                              key.expand(-1, query.shape[1], -1, -1),
                              query * key, relation), dim=-1)
        links = self.link(combined).squeeze(-1)
        return evidence, links, evidence[:, :, None] + links
