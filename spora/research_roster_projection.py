"""Read exact-day role references from a verified synthetic RepairBook."""
from dataclasses import dataclass
import json

from .event_ledger import canonical


ROSTER = 'role_roster:v1'


def _identifier(value):
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError('Expected a nonempty identifier')
    return value


def role_field(role):
    return 'assignment:v1:' + _identifier(role)


def roster_value(people):
    if not isinstance(people, (list, tuple)) or not people:
        raise ValueError('Expected an ordered list of people')
    if len({_identifier(person) for person in people}) != len(people):
        raise ValueError('Duplicate person')
    return canonical(people)


def person_value(person):
    return canonical(['person', _identifier(person)])


def position_value(event, position):
    if type(position) is not int or position < 1:
        raise ValueError('Expected a one-based position')
    return canonical(['position', _identifier(event), position])


@dataclass(frozen=True)
class Binding:
    status: str
    person: str | None = None
    assignment: str | None = None
    referenced: str | None = None
    visible: str | None = None
    assignment_review: str | None = None
    roster_review: str | None = None


def read_role(book, scope, role, *, on, through_hash, known_by=None):
    """Explicit identities stand alone. Positions require the cited roster revision."""
    _identifier(scope)
    _identifier(through_hash)

    def current(field):
        row = book.observation(scope, field, on=on, through_hash=through_hash, known_by=known_by)
        if row is None or row.admitted:
            return row, row is not None
        # A repeated identical fact may be a new daily observation. A semantic
        # alias alone does not attest to the identity or order in this record.
        if row.signal == 'alias':
            history = book.history(scope, field, as_of=on, through_hash=through_hash, known_by=known_by)
            return row, any(prev.event == row.basis and prev.value == row.value for prev in history)
        return row, False

    assignment, ready = current(role_field(role))
    if assignment is None:
        return Binding('no_assignment')
    evidence = dict(assignment=assignment.event, assignment_review=assignment.review)
    if not ready:
        return Binding('pending_assignment', **evidence)
    ref = json.loads(assignment.value)
    match ref:
        case ['person', person] if person_value(person) == assignment.value:
            return Binding('direct', person, **evidence)
        case ['position', event, pos] if position_value(event, pos) == assignment.value:
            evidence['referenced'] = event
        case _:
            raise ValueError('Malformed assignment')
    roster, ready = current(ROSTER)
    if roster is None:
        return Binding('no_roster', **evidence)
    evidence.update(visible=roster.event, roster_review=roster.review)
    if roster.event != event:
        return Binding('revision_mismatch', **evidence)
    # Late evidence must not retroactively validate a guessed source identifier.
    for receipt in book.ledger.ledger_events:
        if receipt['event_id'] == assignment.event:
            return Binding('forward_reference', **evidence)
        if receipt['event_id'] == event:
            break
    else:
        raise ValueError('Roster missing from verified history')
    if not ready:
        return Binding('pending_roster', **evidence)
    people = json.loads(roster.value)
    if roster_value(people) != roster.value:
        raise ValueError('Noncanonical roster')
    if pos > len(people):
        return Binding('out_of_range', **evidence)
    return Binding('resolved', people[pos-1], **evidence)
