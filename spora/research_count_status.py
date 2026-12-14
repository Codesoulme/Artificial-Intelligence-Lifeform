"""Point-in-time evidence for a daily count, including the reason for absence."""
from dataclasses import dataclass

from .research_daily_counts import count_field, daily_counts


@dataclass(frozen=True)
class CountStatus:
    day: str
    status: str
    quantity: int | None = None
    report: str | None = None
    withdrawal: str | None = None
    replaces: str | None = None


def count_statuses(book, entity, unit, days, *, through_hash, known_by=None):
    """Read an already validated RepairBook. Never infer a value from event metadata."""
    days = tuple(days)
    counts = daily_counts(book, entity, unit, days, through_hash=through_hash, known_by=known_by)
    field = count_field(unit)
    latest, prior, withdrawn = {}, {}, {}
    # The quantity projection deliberately omits tombstones. Resolve their provenance
    # from only the visible prefix, with the same last-report-wins convention.
    for event in book.ledger.ledger_events:
        request = event['payload']['request']
        if (request['entity'] == entity and request['field'] == field and
                (known_by is None or request['observed'] <= known_by)):
            day = request['effective']
            if request['action'] == 'report' and day in days:
                prior[day] = latest.get(day)
                latest[day] = event['event_id']
            elif request['action'] == 'withdraw':
                withdrawn[request['target']] = event['event_id']
        if event['event_hash'] == through_hash:
            break
    else:
        raise ValueError('Receipt missing from ledger')

    def describe(day, count):
        report = latest.get(day)
        undo = withdrawn.get(report)
        if count is not None:
            if count.event != report or undo is not None:
                raise ValueError('Count and visible source disagree')
            return CountStatus(day, 'observed', count.quantity, report, replaces=prior[day])
        if report is None:
            return CountStatus(day, 'unseen')
        if undo is not None:
            return CountStatus(day, 'withdrawn', None, report, undo, prior[day])
        return CountStatus(day, 'pending', None, report, replaces=prior[day])

    return tuple(describe(day, count) for day, count in zip(days, counts, strict=True))
