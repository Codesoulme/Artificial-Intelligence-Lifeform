"""Read-only arithmetic dependencies over an already verified synthetic RepairBook."""

from dataclasses import dataclass
from graphlib import TopologicalSorter
from operator import add, sub

from .research_count_status import CountStatus, count_field, count_statuses


@dataclass(frozen=True)
class Evidence:
    name: str
    state: CountStatus
    basis: str | None
    review: str | None


@dataclass(frozen=True)
class Conclusion:
    quantity: int | None
    evidence: tuple[Evidence, ...]


class CountProjection:
    """One unit, exact (entity, day) sources, and named binary expressions."""

    def __init__(self, book, unit, sources, expressions):
        self._book = book
        self._field = count_field(unit)
        self._unit = unit
        self._sources = dict(sources)
        names = set(sources) | set(expressions)
        if (not sources or not expressions or set(sources) & set(expressions)
                or any(not isinstance(k, str) or not k.strip() for k in names)):
            raise ValueError('Expected disjoint named sources and expressions')
        for address in sources.values():
            if (not isinstance(address, tuple) or len(address) != 2
                    or not all(isinstance(s, str) and s.strip() for s in address)):
                raise ValueError('Expected an entity and an effective day')
        graph = TopologicalSorter()
        self._rules = {}
        for name, (left, op, right) in expressions.items():
            if left not in names or right not in names or op not in ('+', '-'):
                raise ValueError('Unknown input or arithmetic operation')
            graph.add(name, left, right)
            self._rules[name] = left, add if op == '+' else sub, right
        self._order = tuple(n for n in graph.static_order() if n in expressions)
        self._previous = {}

    def read(self, *, through_hash, known_by=None):
        """Return a snapshot and the names recomputed since the last successful read."""
        values, changed, recomputed = {}, set(), []
        for name, (entity, day) in self._sources.items():
            state, = count_statuses(self._book, entity, self._unit, (day,),
                                    through_hash=through_hash, known_by=known_by)
            row = self._book.observation(entity, self._field, on=day,
                                         through_hash=through_hash, known_by=known_by)
            proof = Evidence(name, state, row.basis if row else None, row.review if row else None)
            values[name] = Conclusion(state.quantity, (proof,))
            if values[name] != self._previous.get(name):
                changed.add(name)

        # Equal numbers can have different witnesses. Propagate the complete evidence.
        for name in self._order:
            left, operation, right = self._rules[name]
            if left not in changed and right not in changed:
                values[name] = self._previous[name]
                continue
            a, b = values[left], values[right]
            quantity = None if a.quantity is None or b.quantity is None else operation(a.quantity, b.quantity)
            values[name] = Conclusion(quantity, tuple(dict.fromkeys(a.evidence + b.evidence)))
            changed.add(name)
            recomputed.append(name)
        self._previous = values
        return {name: values[name] for name in self._order}, tuple(recomputed)
