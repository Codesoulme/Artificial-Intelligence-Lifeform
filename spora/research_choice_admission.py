"""Read a proposed choice and its current applicability as separate signals."""

import torch
from torch import nn


class ChoiceAdmissionReadout(nn.Module):
    def __init__(self, width, evidence_classes):
        super().__init__()
        self.clause = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 32), nn.GELU())
        self.evidence = nn.Linear(32, evidence_classes)
        self.sequence = nn.GRU(32 + evidence_classes, 32, batch_first=True)
        self.direct = nn.Linear(32, 1)
        self.proposal = nn.Linear(32, 1)
        self.applicability = nn.Linear(32, 1)

    def forward(self, clauses):
        local = self.clause(clauses)
        evidence = self.evidence(local)
        state, _ = self.sequence(torch.cat((local, evidence.softmax(dim=-1)), dim=-1))
        state = state + local
        return (self.direct(state).squeeze(-1), self.proposal(state).squeeze(-1),
                self.applicability(state).squeeze(-1), evidence)
