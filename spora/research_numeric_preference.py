"""Revisable numeric user constraints, separate from observations about offers."""

from enum import IntEnum

import torch
from torch import nn

from spora.research_condition_evidence import ConditionStatus
from spora.research_numeric_conditions import NumericConditionState


class RequirementStrength(IntEnum):
    ABSENT = -1
    UNSPECIFIED = 0
    PREFERRED = 1
    MANDATORY = 2


class CandidateVerdict(IntEnum):
    UNCONSTRAINED = 0
    SATISFIED = 1
    PREFERENCE_MISSED = 2
    PREFERENCE_UNVERIFIED = 3
    BLOCKED = 4
    NEEDS_EVIDENCE = 5
    NEEDS_CLARIFICATION = 6


class NumericPreferenceState(nn.Module):
    """Maintain the latest user constraint and the current evidence for each candidate."""

    def __init__(self, candidates: int, requirements: int):
        super().__init__()
        self.observations = NumericConditionState(candidates, requirements)
        self.register_buffer('threshold', torch.zeros(requirements, dtype=torch.long))
        self.register_buffer('strength', torch.full((requirements,), -1, dtype=torch.int8))
        self.register_buffer('inclusive', torch.ones(requirements, dtype=torch.bool))
        self.register_buffer('revised_at', torch.full((requirements,), -1, dtype=torch.long))

    def _require_slot(self, requirement: int) -> None:
        if not 0 <= requirement < len(self.threshold):
            raise IndexError('Invalid numeric requirement address')

    def _store(self, requirement: int, threshold: int, strength: RequirementStrength,
               inclusive: bool, tick: int) -> bool:
        previous_tick = int(self.revised_at[requirement])
        if tick == previous_tick:
            current = (int(self.threshold[requirement]), int(self.strength[requirement]),
                       bool(self.inclusive[requirement]))
            if current != (threshold, int(strength), inclusive):
                raise ValueError('Conflicting constraint revisions at the same tick')
            return False
        self.threshold[requirement] = threshold
        self.strength[requirement] = int(strength)
        self.inclusive[requirement] = inclusive
        self.revised_at[requirement] = tick
        return True

    @torch.no_grad()
    def revise(self, requirement: int, tick: int, *, threshold: int | None = None,
               strength: RequirementStrength | None = None, inclusive: bool | None = None) -> bool:
        self._require_slot(requirement)
        if tick < 0:
            raise ValueError('A revision tick cannot be negative')
        if tick < int(self.revised_at[requirement]):
            return False
        if threshold is None and strength is None and inclusive is None:
            return False
        previous = RequirementStrength(int(self.strength[requirement]))
        if previous == RequirementStrength.ABSENT and threshold is None:
            raise ValueError('An initial numeric requirement needs a threshold')
        if threshold is not None and (type(threshold) is not int or not -(2**63) <= threshold < 2**63):
            raise ValueError('A threshold must be a fixed-point integer')
        active = int(self.threshold[requirement]) if threshold is None else threshold
        level = RequirementStrength(strength) if strength is not None else previous
        if level == RequirementStrength.ABSENT:
            if strength is not None:
                raise ValueError('Use clear for an explicit withdrawal')
            level = RequirementStrength.UNSPECIFIED
        bound = bool(self.inclusive[requirement]) if inclusive is None else bool(inclusive)
        return self._store(requirement, active, level, bound, tick)

    @torch.no_grad()
    def clear(self, requirement: int, tick: int) -> bool:
        self._require_slot(requirement)
        if tick < 0:
            raise ValueError('A revision tick cannot be negative')
        if tick < int(self.revised_at[requirement]):
            return False
        return self._store(requirement, 0, RequirementStrength.ABSENT, True, tick)

    def assess_candidate(self, candidate: int, requirement: int) -> CandidateVerdict:
        self._require_slot(requirement)
        status = self.observations.check_minimum(candidate, requirement, int(self.threshold[requirement]),
                                                 inclusive=bool(self.inclusive[requirement]))
        strength = RequirementStrength(int(self.strength[requirement]))
        if strength == RequirementStrength.ABSENT:
            return CandidateVerdict.UNCONSTRAINED
        if status == ConditionStatus.VERIFIED:
            return CandidateVerdict.SATISFIED
        if strength == RequirementStrength.PREFERRED:
            return (CandidateVerdict.PREFERENCE_UNVERIFIED if status == ConditionStatus.UNKNOWN
                    else CandidateVerdict.PREFERENCE_MISSED)
        if status == ConditionStatus.UNKNOWN:
            return CandidateVerdict.NEEDS_EVIDENCE
        return (CandidateVerdict.BLOCKED if strength == RequirementStrength.MANDATORY
                else CandidateVerdict.NEEDS_CLARIFICATION)
