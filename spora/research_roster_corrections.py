"""Synthetic corrections pinned to a source observation in a verified RepairBook."""
from dataclasses import dataclass
import json

from .event_ledger import canonical, digest
from .research_roster_projection import ROSTER, person_value, position_value, read_role, role_field, roster_value


@dataclass(frozen=True)
class Source:
    scope: str
    task: str
    on: str
    receipt: str

    @property
    def role(self):
        return digest(canonical([self.scope, self.task, self.on, self.receipt]).encode())


def source_field(task):
    return 'roster_evidence:'+role_field(task)


def source_at(book, scope, task, on, *, through_hash, known_by=None):
    if not through_hash:
        raise ValueError('Expected a receipt')
    row = book.observation(scope, source_field(task), on=on, through_hash=through_hash, known_by=known_by)
    if row is None or not row.admitted:
        return None
    receipt = next(e for e in book.ledger.ledger_events if e['event_id'] == row.event)
    return Source(scope, task, on, receipt['event_hash'])


def correction_at(book, scope, task, on, *, through_hash, known_by=None):
    source = source_at(book, scope, task, on, through_hash=through_hash, known_by=known_by)
    if source is None:
        return None
    return read_role(book, scope, source.role, on=on, through_hash=through_hash, known_by=known_by)


def _check_display(book, source, through_hash):
    if (not isinstance(source, Source) or through_hash != book.ledger.ledger_head_hash or
            source != source_at(book, source.scope, source.task, source.on, through_hash=through_hash)):
        raise ValueError('Source or displayed receipt has changed')


def correct(book, source, event, day, *, through_hash, person=None, position=None):
    _check_display(book, source, through_hash)
    if (person is None) == (position is None):
        raise ValueError('Expected one explicit name or position')
    if person is not None:
        value = person_value(person)
    else:
        # Bind the order shown with the statement. A later revision needs fresh evidence.
        def visible(pin):
            return book.observation(source.scope, ROSTER, on=source.on, through_hash=pin)

        original = visible(source.receipt)
        if not original or not original.admitted or original != visible(through_hash):
            raise ValueError('Missing, pending or changed roster')
        value = position_value(original.event, position)
        people = json.loads(original.value)
        if roster_value(people) != original.value or position > len(people):
            raise ValueError('Invalid position or roster')
    book.submit(event, source.scope, role_field(source.role), day, effective=source.on,
                action='report', source='user_statement', value=value)
    return book.ledger.ledger_head_hash


def withdraw(book, source, event, day, *, through_hash, target):
    _check_display(book, source, through_hash)
    book.submit(event, source.scope, role_field(source.role), day,
                action='withdraw', source='user_undo', target=target)
    return book.ledger.ledger_head_hash
