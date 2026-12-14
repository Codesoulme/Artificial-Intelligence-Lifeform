"""Sequential selection of synthetic local readouts, never a production release gate."""
from copy import copy
from dataclasses import dataclass

from .research_grounded_roles import support_at
from .research_owner_learning import LocalRoles
from .research_ttt_ntp import LowRankFastWeight


POLICIES = ('direct', 'total', 'protect', 'scaled')
SCALES = (1., .5, .25, .125)


@dataclass(frozen=True)
class Trial:
    support: tuple
    scale: float
    correct: frozenset
    reader: LocalRoles


def choose(policy, previous, candidates):
    if policy not in POLICIES or not candidates:
        raise ValueError('Missing policy or candidates')
    if policy == 'direct':
        return candidates[0]
    options = candidates if policy == 'scaled' else candidates[:1]
    eligible = [trial for trial in options if len(trial.correct) > len(previous.correct)
                and (policy == 'total' or previous.correct <= trial.correct)]
    return max(eligible, key=lambda trial: (len(trial.correct), trial.scale), default=previous)


class RoleSelection:
    """Consume a validated RepairBook in order. Reconstruct a past state by replay, not rewinding."""

    def __init__(self, base, anchors, features, grants, guard):
        self._inputs = base, anchors, features
        self._grants = tuple(grants)
        self._guard = tuple(guard)
        if not self._guard or any(type(y) is not int or y not in range(3) for _, y in self._guard):
            raise ValueError('Expected labeled selection probes')
        self.parent = self._trial(LocalRoles(*self._inputs, {}), (), 0.)
        self.selected = dict.fromkeys(POLICIES, self.parent)
        self.receipt = ''
        self._seen = ()

    def _trial(self, reader, support, scale):
        if scale not in (0., 1.) and reader.bank is not None:
            reader = copy(reader)
            reader.bank = LowRankFastWeight(reader.bank.keys, reader.bank.values * scale)
        correct = frozenset(i for i, (x, y) in enumerate(self._guard) if reader.read(x)['local'] == y)
        return Trial(support, scale, correct, reader)

    def advance(self, book, *, through_hash):
        event = next((e for e in book.ledger.ledger_events if e['event_hash'] == through_hash), None)
        if not event or event['parent_hash'] != self.receipt:
            raise ValueError('Expected the next consecutive receipt')
        support = support_at(book, self._grants, through_hash=through_hash)
        current = tuple(support.items())
        # Even rejected candidates influenced the trajectory. Discard selection history
        # on evidence loss, not just readers whose active weights used a revoked source.
        reset = not set(self._seen).issubset(current)
        if current != self._seen:
            candidates = [self.parent]
            if current:
                full = LocalRoles(*self._inputs, support)
                candidates = [self._trial(full, current, scale) for scale in SCALES]
            updated = {p: choose(p, self.parent if reset else previous, candidates)
                       for p, previous in self.selected.items()}
            if any(not set(t.support).issubset(current) for t in updated.values()):
                raise ValueError('Stale teaching grant')
            self.selected = updated
        self._seen, self.receipt = current, through_hash
        return reset
