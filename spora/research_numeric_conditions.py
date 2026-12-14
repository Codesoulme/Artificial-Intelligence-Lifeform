"""Typed numeric evidence on the existing candidate and requirement addresses."""

from dataclasses import dataclass

import torch
from torch import nn

from spora.research_condition_evidence import ConditionStatus
from spora.research_evidence_qualification import Assessment, AssessedConditionState


@dataclass(frozen=True)
class NumericInterval:
    lower: int
    upper: int

    def __post_init__(self):
        if not isinstance(self.lower, int) or not isinstance(self.upper, int):
            raise TypeError('Numeric evidence requires a fixed-point integer interval')
        if not -(2**63) <= self.lower <= self.upper < 2**63:
            raise ValueError('Invalid integer interval bounds')

    def minimum(self, threshold: int, *, inclusive: bool = True) -> ConditionStatus:
        if self.lower > threshold or inclusive and self.lower == threshold:
            return ConditionStatus.VERIFIED
        if self.upper < threshold or not inclusive and self.upper == threshold:
            return ConditionStatus.DENIED
        return ConditionStatus.UNKNOWN


class NumericConditionState(nn.Module):
    """Scoped numeric facts with the same freshness semantics as condition evidence."""

    def __init__(self, candidates: int, requirements: int):
        super().__init__()
        self.evidence = AssessedConditionState(candidates, requirements)
        self.register_buffer('bounds', torch.zeros((candidates, requirements, 2), dtype=torch.long))

    @torch.no_grad()
    def record(self, candidate: int, requirement: int, value: NumericInterval, tick: int) -> bool:
        # A repeated timestamp must agree on the numeric value as well as the assessment.
        previous = self.evidence.resolve(candidate, requirement)
        previous_tick = int(self.evidence.checked_at[candidate, requirement])
        bounds = (value.lower, value.upper)
        if tick == previous_tick and previous == ConditionStatus.VERIFIED:
            if tuple(self.bounds[candidate, requirement].tolist()) != bounds:
                raise ValueError('Conflicting numeric facts at the same address and tick')
        changed = self.evidence.assess(candidate, requirement, Assessment.VERIFIED, tick)
        if changed:
            self.bounds[candidate, requirement, 0] = bounds[0]
            self.bounds[candidate, requirement, 1] = bounds[1]
        return changed

    def unverified(self, candidate: int, requirement: int, tick: int) -> bool:
        return self.evidence.assess(candidate, requirement, Assessment.UNVERIFIED, tick)

    def retract(self, candidate: int, requirement: int, tick: int) -> bool:
        return self.evidence.assess(candidate, requirement, Assessment.RETRACTED, tick)

    def check_minimum(self, candidate: int, requirement: int, threshold: int, *,
                      fresh: bool = True, inclusive: bool = True) -> ConditionStatus:
        status = (self.evidence.current if fresh else self.evidence.resolve)(candidate, requirement)
        if status != ConditionStatus.VERIFIED:
            return ConditionStatus.UNKNOWN
        low, high = self.bounds[candidate, requirement].tolist()
        return NumericInterval(low, high).minimum(threshold, inclusive=inclusive)
