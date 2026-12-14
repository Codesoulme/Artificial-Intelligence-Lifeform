"""One-candidate exceptions to a specific revision of a numeric requirement."""

from enum import IntEnum

import torch

from spora.research_numeric_preference import CandidateVerdict, NumericPreferenceState


class ScopeUpdate(IntEnum):
    UNRESOLVED = 0
    CANDIDATE_ONLY = 1
    ALL_CANDIDATES = 2


class NumericExceptionState(NumericPreferenceState):
    """Record an explicit concession against the policy and evidence that were shown."""

    def __init__(self, candidates: int, requirements: int):
        super().__init__(candidates, requirements)
        shape = (candidates, requirements)
        self.register_buffer('exception_rule', torch.full(shape, -1, dtype=torch.long))
        self.register_buffer('exception_evidence', torch.full(shape, -1, dtype=torch.long))
        self.register_buffer('exception_tick', torch.full(shape, -1, dtype=torch.long))

    def _versions(self, candidate: int, requirement: int) -> tuple[int,int]:
        self._require_slot(requirement)
        self.observations.evidence._require_address(candidate, requirement)
        return (int(self.revised_at[requirement]),
                int(self.observations.evidence.checked_at[candidate, requirement]))

    def _known_shortfall(self, candidate: int, requirement: int) -> bool:
        return self.assess_candidate(candidate, requirement) in (
            CandidateVerdict.BLOCKED, CandidateVerdict.PREFERENCE_MISSED, CandidateVerdict.NEEDS_CLARIFICATION,
        )

    @torch.no_grad()
    def authorize(self, candidate: int, requirement: int, tick: int, *,
                  rule_revision: int, evidence_revision: int) -> bool:
        rule, observed = self._versions(candidate, requirement)
        previous = int(self.exception_tick[candidate, requirement])
        if tick < 0:
            raise ValueError('An exception tick cannot be negative')
        if (rule, observed) != (rule_revision, evidence_revision) or tick <= max(rule, observed, previous):
            return False
        if not self._known_shortfall(candidate, requirement):
            return False
        self.exception_rule[candidate, requirement] = rule
        self.exception_evidence[candidate, requirement] = observed
        self.exception_tick[candidate, requirement] = tick
        return True

    def has_exception(self, candidate: int, requirement: int) -> bool:
        rule, observed = self._versions(candidate, requirement)
        granted = int(self.exception_tick[candidate, requirement])
        return (granted >= 0 and int(self.exception_rule[candidate, requirement]) == rule
                and int(self.exception_evidence[candidate, requirement]) == observed
                and self._known_shortfall(candidate, requirement))

    @torch.no_grad()
    def consume(self, candidate: int, requirement: int, tick: int) -> bool:
        if tick < 0:
            raise ValueError('A consumption tick cannot be negative')
        if not self.has_exception(candidate, requirement) or tick <= int(self.exception_tick[candidate, requirement]):
            return False
        self.exception_rule[candidate, requirement] = -1
        self.exception_evidence[candidate, requirement] = -1
        self.exception_tick[candidate, requirement] = tick
        return True
