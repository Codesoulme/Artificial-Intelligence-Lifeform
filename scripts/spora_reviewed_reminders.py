"""Isolated minute-of-day readout. No scheduling, model updates or real user data."""
from contextlib import ExitStack
from dataclasses import asdict, dataclass
import sqlite3
from typing import TYPE_CHECKING

from spora.research_feedback_permission import fingerprint

if TYPE_CHECKING:
    from scripts.spora_feedback_review import Heads


ROUTE = 'synthetic_reminder_v1'
SOURCES = {'notice-a': 'start', 'notice-b': 'start', 'lead': 'lead', 'other': 'other'}


@dataclass(frozen=True)
class Reading:
    minute: int | None
    dependencies: tuple


def sources(service, pins):
    # Same lock order as Review.accept; the read is a snapshot, not an action permit.
    with ExitStack() as stack:
        for suffix in ('.generation.sqlite3', '.explicit.sqlite3'):
            path = service.journal.with_suffix(suffix)
            db = sqlite3.connect(path.resolve().as_uri()+'?mode=rw', uri=True)
            stack.callback(db.close)
            db.execute('BEGIN IMMEDIATE')
        state = service._read(pins)
    groups = {name: [] for name in SOURCES.values()}
    for pin, item in state.active().items():
        ref, scope = item['observation'], item['scope']
        row = state.records[state.book.index[ref].generation]
        if row.get('provenance_route') != ROUTE:
            continue
        name = SOURCES[row['user_input']]
        if scope != ('preference' if name == 'lead' else 'correction'):
            continue
        raw = state.book.notes[ref]['text']
        if not raw.isascii() or not raw.isdecimal() or len(raw) > 4 or int(raw) >= 1440:
            raise ValueError('Expected synthetic minutes')
        groups[name].append((int(raw), (pin, ref, scope)))
    result = {}
    for name, rows in groups.items():
        values = {v for v, _ in rows}
        result[name] = Reading(rows[0][0] if len(values) == 1 else None,
                               tuple(sorted(dep for _, dep in rows)))
    return result


def reminder(start, lead):
    minute = None
    if start.minute is not None and lead.minute is not None and start.minute >= lead.minute:
        minute = start.minute - lead.minute
    return Reading(minute, start.dependencies + lead.dependencies)


def handle(reading):
    return fingerprint([ROUTE, reading.minute, reading.dependencies])


@dataclass(frozen=True)
class SessionReceipt:
    """Synthetic historical inputs. Retain the session and digest outside the snapshot."""

    session: str
    heads: 'Heads'
    start: Reading
    lead: Reading
    result_hash: str

    @classmethod
    def capture(cls, service, pins, *, session):
        if not isinstance(session, str) or not session.strip():
            raise ValueError('Missing session')
        rows = sources(service, pins)
        start, lead = rows['start'], rows['lead']
        return cls(session, pins, start, lead, handle(reminder(start, lead)))

    def digest(self):
        return fingerprint(['spora-session-replay-v1', ROUTE, asdict(self)])

    def replay(self, *, session, expected_digest):
        if self.session != session or self.digest() != expected_digest:
            raise ValueError('Wrong session or changed receipt')
        past = reminder(self.start, self.lead)
        if handle(past) != self.result_hash:
            raise ValueError('Historical calculation changed')
        return past

    def resume(self, service, current_heads, *, session, expected_digest):
        """Return only a current reading and whether the old derivation still applies."""
        past = self.replay(session=session, expected_digest=expected_digest)
        # Never substitute the receipt's historical heads for the host's current ones.
        rows = sources(service, current_heads)
        inputs = rows['start'], rows['lead']
        if past.minute is not None and inputs == (self.start, self.lead):
            return past, True
        return reminder(*inputs), False


class Reminders:
    """Reuse only a derived value whose complete inputs still agree."""

    def __init__(self, service):
        self.service = service
        self._snapshot = None

    def prepare(self, pins):
        rows = sources(self.service, pins)
        inputs = rows['start'], rows['lead']
        snapshot = self._snapshot
        if snapshot is None or inputs != snapshot[0]:
            snapshot = inputs, reminder(*inputs)
            self._snapshot = snapshot
        return handle(snapshot[1])

    def read(self, pins, candidate):
        rows = sources(self.service, pins)
        snapshot = self._snapshot
        if (snapshot is None or candidate != handle(snapshot[1])
                or (rows['start'], rows['lead']) != snapshot[0]):
            raise ValueError('Stale reminder')
        return snapshot[1]
