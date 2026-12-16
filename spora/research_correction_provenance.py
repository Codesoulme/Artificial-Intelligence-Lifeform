"""Explain a synthetic correction at a receipt without exposing withdrawn values."""
from dataclasses import dataclass

from .research_roster_corrections import correction_at, role_field, source_at, source_field


@dataclass(frozen=True)
class CorrectionEvidence:
    status: str
    source: str | None = None
    assignment: str | None = None
    withdrawal: str | None = None
    referenced: str | None = None
    visible: str | None = None
    person: str | None = None


def _withdrawal(book, scope, field, on, through_hash, known_by):
    # Only the last exact-day report can win. An undo does not revive an older one.
    report = undo = None
    for event in book.ledger.ledger_events:
        request = event['payload']['request']
        if known_by is not None and request['observed'] > known_by:
            break
        if request['entity'] == scope and request['field'] == field:
            if request['action'] == 'report' and request['effective'] == on:
                report, undo = event['event_id'], None
            elif request['action'] == 'withdraw' and request['target'] == report:
                undo = event['event_id']
        if event['event_hash'] == through_hash:
            break
    return report, undo


def explain(book, scope, task, on, *, through_hash, known_by=None):
    """Read only from a verified RepairBook. Source is a hash, other links are event keys."""
    bounds = dict(through_hash=through_hash, known_by=known_by)
    source = source_at(book, scope, task, on, **bounds)
    if source is None:
        field = source_field(task)
        if book.observation(scope, field, on=on, **bounds) is not None:
            return CorrectionEvidence('pending_source')
        report, undo = _withdrawal(book, scope, field, on, through_hash, known_by)
        if undo:
            receipt = next(e['event_hash'] for e in book.ledger.ledger_events if e['event_id'] == report)
            return CorrectionEvidence('source_withdrawn', receipt, withdrawal=undo)
        return CorrectionEvidence('no_source')
    binding = correction_at(book, scope, task, on, **bounds)
    if binding.status == 'no_assignment':
        report, undo = _withdrawal(book, scope, role_field(source.role), on, through_hash, known_by)
        if undo:
            return CorrectionEvidence('withdrawn', source.receipt, report, undo)
    return CorrectionEvidence(binding.status, source.receipt, binding.assignment,
                              referenced=binding.referenced, visible=binding.visible, person=binding.person)
