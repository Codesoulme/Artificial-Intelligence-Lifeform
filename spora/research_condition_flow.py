"""Scope Chinese evidence to a registered condition and write its latest assessment."""

from dataclasses import dataclass
import re

from torch import nn

from .research_evidence_qualification import Assessment, EvidenceQualificationHead


NO_UPDATE = len(Assessment)
_CLAUSE = re.compile(r'[^。！？；;!?\n]+')


@dataclass(frozen=True)
class ScopedClause:
    text: str
    field: str
    address: tuple[int, int]


class ConditionRegistry:
    """Resolve explicit names and field phrases against a bounded working state."""

    def __init__(self, names, fields):
        self.names, self.fields = tuple(names), tuple(fields)
        if any(not terms or any(not isinstance(s, str) or not s.strip() for s in terms)
               or len(terms) != len(set(terms)) for terms in (self.names, self.fields)):
            raise ValueError('Condition names and fields must be nonempty and distinct')

    def address(self, text):
        names = [i for i, name in enumerate(self.names) if name in text]
        fields = [i for i, field in enumerate(self.fields) if field in text]
        return (names[0], fields[0]) if len(names) == len(fields) == 1 else None

    def clauses(self, text):
        result = []
        for match in _CLAUSE.finditer(text):
            clause = match.group().strip()
            address = self.address(clause)
            if address is not None:
                result.append(ScopedClause(clause, self.fields[address[1]], address))
        return result


def write_assessments(state, observations, tick):
    """Commit one consistent assessment per address for an observed turn."""
    if tick < 0:
        raise ValueError('An evidence tick cannot be negative')
    proposed = {}
    for address, label in observations:
        if label != NO_UPDATE:
            proposed.setdefault(address, set()).add(Assessment(label))
    ready = {}
    for address, labels in proposed.items():
        state.current(*address)
        if len(labels) == 1:
            assessment, = labels
            latest = max(int(state.observed_at[address]), int(state.checked_at[address]))
            if tick > latest:
                ready[address] = assessment
    return {address: status for address, status in ready.items() if state.assess(*address, status, tick)}


class ScopedConditionReadout(nn.Module):
    """Reuse a condition feature trunk and distinguish no write from uncertainty."""

    def __init__(self, width, *, factored=False):
        super().__init__()
        self.shared = EvidenceQualificationHead(width).shared
        self.event = nn.Linear(40, 1) if factored else None
        self.update = nn.Linear(40, NO_UPDATE if factored else NO_UPDATE + 1)

    def forward(self, features):
        return self.update(self.shared(features))

    def evidence(self, features):
        if self.event is None:
            raise ValueError('This readout does not separate event scope from assessment')
        hidden = self.shared(features)
        return self.event(hidden).squeeze(-1), self.update(hidden)
