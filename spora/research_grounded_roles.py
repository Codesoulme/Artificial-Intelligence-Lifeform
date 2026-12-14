"""Isolated two-observation teaching grants for the synthetic numeric role reader."""
from collections import defaultdict
from dataclasses import dataclass

from .research_count_status import count_statuses
from .research_owner_learning import LocalRoles


@dataclass(frozen=True)
class RoleGrant:
    review_hash: str
    entity: str
    field: str
    days: tuple[str, str]
    reports: tuple[str, str]
    values: tuple[str, str]
    question: str
    label: int
    source: str


def _matches(book, grant, pin, review):
    rows = [book.observation(grant.entity, grant.field, on=d, through_hash=pin) for d in grant.days]
    if any(row is None for row in rows):
        return False
    first, last = rows
    if (tuple(r.event for r in rows) != grant.reports or tuple(r.value for r in rows) != grant.values
            or last.review != review or last.basis != first.event):
        return False
    if grant.field.startswith('daily_count:'):
        states = count_statuses(book, grant.entity, grant.field.split(':', 1)[1], grant.days, through_hash=pin)
        return all(s.status == 'observed' for s in states)
    return first.admitted and last.admitted


def support_at(book, grants, *, through_hash):
    """Use a validated RepairBook and a separately pinned synthetic experiment manifest.

    The grant starts at its review receipt, never at a backdated effective date.
    An old grant cannot transfer to a new report, review or fork with the same names.
    """
    visible = {}
    for event in book.ledger.ledger_events:
        visible[event['event_hash']] = event
        if event['event_hash'] == through_hash:
            break
    else:
        raise ValueError('Unknown receipt')
    by_review = {}
    for grant in grants:
        if (grant.source != 'synthetic_role_confirmation' or type(grant.label) is not int
                or grant.label not in range(3) or not isinstance(grant.question, str) or not grant.question.strip()
                or len(grant.days) != 2 or grant.days[0] >= grant.days[1]
                or grant.review_hash in by_review):
            raise ValueError('Invalid or duplicate teaching grant')
        by_review[grant.review_hash] = grant

    groups = defaultdict(list)
    # Ledger order, not manifest order, fixes the order of the low-rank solve.
    for pin, event in visible.items():
        grant = by_review.get(pin)
        if grant is None:
            continue
        request = event['payload']['request']
        review = event['event_id']
        if (request['action'] != 'review' or request['source'] != 'user_confirmation'
                or not _matches(book, grant, pin, review)):
            raise ValueError('Grant does not match the reviewed observations')
        if _matches(book, grant, through_hash, review):
            groups[grant.question].append((grant.label, pin))
    return {question: (items[0][0], tuple(pin for _, pin in items))
            for question, items in groups.items() if len({label for label, _ in items}) == 1}


class GroundedRoles:
    """Single-writer research reader. Keep features, parent and grant manifest frozen."""

    def __init__(self, base, anchors, features, grants):
        self._inputs = base, anchors, features
        self._grants = tuple(grants)
        self._active = None
        self._reader = None
        self.builds = 0

    def read_batch(self, book, queries, *, through_hash=None):
        head = book.ledger.ledger_head_hash
        pin = head if through_hash is None else through_hash
        support = ({} if through_hash is None and not head else
                   support_at(book, self._grants, through_hash=pin))
        # Jointly solved coefficients are coupled. Slicing the old bank is not a rollback.
        ordered = tuple(support.items())
        reader = self._reader if ordered == self._active else LocalRoles(*self._inputs, support)
        answers = [reader.read(x) for x in queries]
        if through_hash is None:
            if book.ledger.ledger_head_hash != head:
                raise ValueError('Receipt changed during read')
            if reader is not self._reader:
                self._reader, self._active = reader, ordered
                self.builds += 1
        return dict(receipt=pin, support=support, predictions=answers)
