"""Bounded, model-owned condition evidence. Addresses are resolved by the caller."""

from enum import IntEnum

import torch
from torch import nn


class ConditionStatus(IntEnum):
    DENIED = -1
    UNKNOWN = 0
    VERIFIED = 1


class ConditionEvidenceState(nn.Module):
    """Keep the latest observation for each (entity, requirement) address."""

    def __init__(self, candidates: int, requirements: int):
        super().__init__()
        if candidates < 1 or requirements < 1:
            raise ValueError('Condition state needs positive dimensions')
        self.register_buffer('status', torch.zeros((candidates, requirements), dtype=torch.int8))
        self.register_buffer('observed_at', torch.full((candidates, requirements), -1, dtype=torch.long))

    def _require_address(self, candidate: int, condition: int):
        candidates, requirements = self.status.shape
        if not 0 <= candidate < candidates or not 0 <= condition < requirements:
            raise IndexError('Invalid condition evidence address')

    @torch.no_grad()
    def observe(self, candidate: int, condition: int, status: ConditionStatus, tick: int) -> bool:
        self._require_address(candidate, condition)
        status = ConditionStatus(status)
        if tick < 0:
            raise ValueError('An evidence tick cannot be negative')
        previous = int(self.observed_at[candidate, condition])
        if tick < previous:
            return False
        if tick == previous:
            if int(self.status[candidate, condition]) != int(status):
                raise ValueError('Different evidence at the same address and tick')
            return False
        self.status[candidate, condition] = int(status)
        self.observed_at[candidate, condition] = tick
        return True

    def resolve(self, candidate: int, condition: int, *, since: int = 0) -> ConditionStatus:
        self._require_address(candidate, condition)
        if int(self.observed_at[candidate, condition]) < since:
            return ConditionStatus.UNKNOWN
        return ConditionStatus(int(self.status[candidate, condition]))

    def permits(self, candidate: int, condition: int, *, since: int = 0) -> bool:
        return self.resolve(candidate, condition, since=since) == ConditionStatus.VERIFIED


class ConditionEvidenceReadout(nn.Module):
    def __init__(self, width: int, requirements: int):
        super().__init__()
        self.state = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 36), nn.GELU())
        self.requirement = nn.Linear(36, requirements)
        self.polarity = nn.Linear(36, 2)

    def forward(self, clauses):
        state = self.state(clauses)
        return self.requirement(state), self.polarity(state)
