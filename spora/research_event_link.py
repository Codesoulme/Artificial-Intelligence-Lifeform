"""Candidate-specific reads from shared proposal and user-clause representations."""

import torch
from torch import nn


class EventLinkHead(nn.Module):
    def __init__(self, width: int, *, linked: bool, size: int = 64):
        super().__init__()
        self.linked = linked
        self.context = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, size), nn.GELU())
        self.address = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, size))
        self.value = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, size))
        self.proposal = nn.Sequential(nn.LayerNorm(2 * width), nn.Linear(2 * width, size), nn.GELU())
        self.location = nn.Linear(7, size, bias=False)
        self.cue = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, size), nn.GELU())
        self.actions = nn.Sequential(nn.LayerNorm(4 * size), nn.Linear(4 * size, size), nn.GELU(), nn.Linear(size, 3))
        if linked:
            self.proposal_query = nn.Linear(3 * size, size)
            self.cue_query = nn.Linear(3 * size, size)
            self.no_proposal = nn.Linear(size, 1)
            self.no_cue = nn.Linear(size, 1)

    @staticmethod
    def average(values, present):
        weights = present.to(values.dtype)
        return (values * weights.unsqueeze(-1)).sum(1) / weights.sum(1, keepdim=True).clamp_min(1)

    @staticmethod
    def point(values, present, query, null):
        scores = (values * query.unsqueeze(1)).sum(-1) / values.shape[-1] ** .5
        logits = torch.cat((null(query), scores.masked_fill(~present, float('-inf'))), dim=1)
        read = (values * logits.softmax(-1)[:, 1:, None]).sum(1)
        return read, logits

    def forward(self, context, address, value, proposals, locations, proposal_mask, cues, cue_mask):
        state = self.context(context)
        candidate = self.address(address) + self.value(value)
        sources = self.proposal(proposals) + self.location(locations)
        confirmations = self.cue(cues)
        cue_summary = self.average(confirmations, cue_mask)
        proposal_logits, cue_logits = None, None
        if self.linked:
            question = self.proposal_query(torch.cat((state, candidate, cue_summary), dim=-1))
            source_summary, proposal_logits = self.point(sources, proposal_mask, question, self.no_proposal)
            question = self.cue_query(torch.cat((state, candidate, source_summary), dim=-1))
            cue_summary, cue_logits = self.point(confirmations, cue_mask, question, self.no_cue)
        else:
            source_summary = self.average(sources, proposal_mask)
        logits = self.actions(torch.cat((state, candidate, source_summary, cue_summary), dim=-1))
        return logits, proposal_logits, cue_logits
