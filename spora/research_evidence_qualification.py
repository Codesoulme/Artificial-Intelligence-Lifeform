"""Separate evidence assessments from the truth value of a condition."""

from enum import IntEnum

import torch
from torch import nn

from spora.research_condition_evidence import ConditionEvidenceState, ConditionStatus


class Assessment(IntEnum):
    UNVERIFIED = 0
    DENIED = 1
    VERIFIED = 2
    RETRACTED = 3


class AssessedConditionState(ConditionEvidenceState):
    """Keep both the last established fact and the latest attempt to verify it."""

    def __init__(self, candidates: int, requirements: int):
        super().__init__(candidates, requirements)
        self.register_buffer('checked_at', torch.full_like(self.observed_at, -1))
        self.register_buffer('assessment', torch.zeros_like(self.status))

    @torch.no_grad()
    def assess(self, candidate: int, requirement: int, verdict: Assessment, tick: int) -> bool:
        self._require_address(candidate, requirement)
        verdict = Assessment(verdict)
        if tick < 0:
            raise ValueError('An assessment tick cannot be negative')
        known_at = int(self.observed_at[candidate, requirement])
        checked_at = int(self.checked_at[candidate, requirement])
        if tick < max(known_at, checked_at):
            return False
        if tick == checked_at:
            if verdict != Assessment(int(self.assessment[candidate, requirement])):
                raise ValueError('Conflicting assessments at the same address and tick')
            return False
        if verdict != Assessment.UNVERIFIED:
            evidence = {
                Assessment.VERIFIED: ConditionStatus.VERIFIED,
                Assessment.DENIED: ConditionStatus.DENIED,
                Assessment.RETRACTED: ConditionStatus.UNKNOWN,
            }[verdict]
            super().observe(candidate, requirement, evidence, tick)
        self.checked_at[candidate, requirement] = tick
        self.assessment[candidate, requirement] = int(verdict)
        return True

    def observe(self, candidate: int, condition: int, status: ConditionStatus, tick: int) -> bool:
        verdict = {
            ConditionStatus.UNKNOWN: Assessment.RETRACTED,
            ConditionStatus.DENIED: Assessment.DENIED,
            ConditionStatus.VERIFIED: Assessment.VERIFIED,
        }[ConditionStatus(status)]
        return self.assess(candidate, condition, verdict, tick)

    def current(self, candidate: int, requirement: int) -> ConditionStatus:
        """Require evidence at least as recent as the last relevant assessment."""
        self._require_address(candidate, requirement)
        since = max(0, int(self.checked_at[candidate, requirement]))
        return self.resolve(candidate, requirement, since=since)


class EvidenceQualificationHead(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.shared = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 40), nn.GELU())
        self.direct = nn.Linear(40, 3)
        self.attested = nn.Linear(40, 1)
        self.asserted = nn.Linear(40, 1)

    def forward(self, features):
        state = self.shared(features)
        return self.direct(state), self.attested(state).squeeze(-1), self.asserted(state).squeeze(-1)
