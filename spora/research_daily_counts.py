"""Read explicitly typed synthetic daily totals, not changes in persistent state."""
from dataclasses import dataclass
from datetime import date

from .research_bitemporal_repair import RepairBook


@dataclass(frozen=True)
class DailyCount:
    day: str
    event: str
    quantity: int


def count_field(unit: str) -> str:
    if not isinstance(unit, str) or not unit or unit != unit.strip():
        raise ValueError('Expected an explicit count unit')
    return 'daily_count:' + unit


def daily_counts(book: RepairBook, entity, unit, days, *, through_hash, known_by=None):
    """One report per date after revision selection. Missing evidence never means zero."""
    days = tuple(days)
    if (not days or any(not isinstance(d, str) or date.fromisoformat(d).isoformat() != d for d in days)
            or len(set(days)) != len(days) or not isinstance(through_hash, str) or not through_hash):
        raise ValueError('Expected distinct ISO dates and an explicit receipt')
    rows = book.view(entity, count_field(unit), known_by=known_by, through_hash=through_hash)
    by_day = {r.effective: r for r in rows}
    admitted = {r.event: r.value for r in rows if r.admitted}

    def read(day):
        row = by_day.get(day)
        if row is None:
            return None
        # An identical number observed again is a new measurement. A semantic alias is not.
        repeat = row.signal == 'alias' and admitted.get(row.basis) == row.value
        if not (row.admitted or repeat):
            return None
        text = row.value
        if not text.isascii() or not text.isdecimal() or (len(text) > 1 and text.startswith('0')):
            raise ValueError('Expected a canonical nonnegative daily count')
        return DailyCount(day, row.event, int(text))

    return tuple(read(d) for d in days)
