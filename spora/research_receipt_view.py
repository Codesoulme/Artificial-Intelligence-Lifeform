"""Host-pinned historical reads over a synthetic RepairBook, independent of date predictions."""
from dataclasses import dataclass
from itertools import islice

from .research_bitemporal_repair import RepairBook, _day


@dataclass(frozen=True)
class ReadReceipt:
    """An inclusive global ledger boundary. The host must retain it independently."""

    count: int
    ledger_head_hash: str

    def __post_init__(self):
        if type(self.count) is not int or self.count < 0:
            raise ValueError('Invalid receipt count')
        head = self.ledger_head_hash
        if (not isinstance(head, str) or len(head) != (64 if self.count else 0)
                or any(c not in '0123456789abcdef' for c in head)):
            raise ValueError('Invalid receipt hash')

    @classmethod
    def capture(cls, book):
        summary = book.ledger.verify_event_ledger()
        return cls(summary['events'], summary['head_hash'])

    def restore(self, events, scorer):
        # Never run the comparison scorer on records received after the chosen point.
        prefix = list(islice(events, self.count))
        if len(prefix) != self.count or (prefix and prefix[-1]['event_hash'] != self.ledger_head_hash):
            raise ValueError('Missing or divergent receipt prefix')
        return RepairBook.replay(prefix, scorer, mode='full')


class ObservationView:
    """Expose only the pinned head to existing research query functions."""

    def __init__(self, events, scorer, *, receipt, known_by=None):
        if not isinstance(receipt, ReadReceipt):
            raise ValueError('An explicit host receipt is required')
        self._limit = _day(known_by) if known_by is not None else None
        self._book = receipt.restore(events, scorer)
        self._receipt = receipt

    @property
    def ledger(self):
        return self._receipt

    def observation(self, entity, field, *, on, known_by=None, through_hash=None):
        if through_hash is not None and through_hash != self._receipt.ledger_head_hash:
            raise ValueError('Query cannot replace the pinned receipt')
        if self._limit is not None and (known_by is None or _day(known_by) > self._limit):
            known_by = self._limit.isoformat()
        # Empty ledgers have no event hash. The restored book is then physically empty.
        return self._book.observation(entity, field, on=on, known_by=known_by,
                                      through_hash=self._receipt.ledger_head_hash or None)
