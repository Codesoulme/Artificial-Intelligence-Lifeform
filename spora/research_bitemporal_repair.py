"""Synthetic, append-only repair of comparisons whose effective predecessor changed."""

from bisect import bisect_right
from dataclasses import asdict, dataclass
from datetime import date

from .event_ledger import canonical, digest
from .research_revision_ledger import verify_ledger_events
from .research_revision_state import RevisionState
from .research_version_timeline import effective_order


@dataclass(frozen=True)
class Decision:
    event: str
    effective: str
    value: str
    basis: str | None
    signal: str
    review: str | None

    @property
    def admitted(self):
        return self.signal in ('initial', 'change')


def _day(text):
    if not isinstance(text, str) or date.fromisoformat(text).isoformat() != text:
        raise ValueError('Expected ISO calendar day')
    return date.fromisoformat(text)


class RepairBook:
    """One immutable decision view per observation. The scorer must be frozen for replay."""

    kind = 'synthetic.bitemporal_repair.v1'

    def __init__(self, scorer, *, mode='local'):
        if mode not in ('local', 'full', 'target_only'):
            raise ValueError('Unknown repair policy')
        self.scorer = scorer
        self.mode = mode
        self.ledger = RevisionState()
        self.comparisons = 0
        self._reports = {}
        self._views = {}
        self._versions = {}
        self._requests = {}
        self._reviews = {}
        self._withdrawn = set()
        self._latest = None

    def view(self, entity, field, *, known_by=None, through_hash=None):
        """Intersect the inclusive calendar cutoff with an optional global receipt."""
        views = self._views.get((entity, field), ())
        stop = len(views)
        if known_by is not None:
            stop = bisect_right(views, _day(known_by), key=lambda item: item[0])
        if through_hash is not None:
            if not isinstance(through_hash, str) or through_hash not in self._versions:
                raise ValueError('Unknown observation receipt')
            stop = bisect_right(views, self._versions[through_hash], hi=stop, key=lambda item: item[1])
        return views[stop-1][2] if stop else ()

    def history(self, entity, field, *, as_of=None, known_by=None, through_hash=None):
        cutoff = _day(as_of) if as_of is not None else None
        return tuple(row for row in self.view(entity, field, known_by=known_by, through_hash=through_hash)
                     if row.admitted and (cutoff is None or _day(row.effective) <= cutoff))

    def observation(self, entity, field, *, on, known_by=None, through_hash=None):
        """Exact-day evidence, including its decision status. Never carry a prior day forward."""
        _day(on)
        rows = self.view(entity, field, known_by=known_by, through_hash=through_hash)
        stop = bisect_right(rows, on, key=lambda row: row.effective)
        return rows[stop-1] if stop and rows[stop-1].effective == on else None

    def _project(self, key, reports, day, reviews, withdrawn):
        previous = {r.event: r for r in self.view(*key)}
        positions = effective_order([(_day(r['effective']), _day(r['observed'])) for _, r in reports],
                                    as_of=day, known_by=day)
        decisions = []
        current = None
        calls = 0
        for position in positions:
            event, report = reports[position]
            # Select the winning same-day revision before masking a withdrawal: no revival.
            if event in withdrawn:
                continue
            value = report['value']
            basis = current.event if current else None
            proof = reviews.get(event)
            if proof and proof[0] != basis:
                # Invalidation is permanent; returning to an older predecessor is not reauthorization.
                reviews[event] = proof = (None, 'uncertain', None)
            old = previous.get(event)
            if proof:
                _, signal, review = proof
            elif not current:
                signal, review = 'initial', None
            elif value == current.value:
                signal, review = 'alias', None
            elif (self.mode != 'full' and old and old.basis is not None and old.review is None
                  and (old.basis == basis or self.mode == 'target_only')):
                signal, review = old.signal, None
            else:
                signal = self.scorer(key, current.value, value)
                calls += 1
                if signal not in ('alias', 'change', 'uncertain'):
                    raise ValueError('Invalid frozen decision')
                review = None
            row = Decision(event, report['effective'], value, basis, signal, review)
            decisions.append(row)
            if row.admitted:
                current = row
        return tuple(decisions), calls

    def submit(self, event, entity, field, observed, *, action, source, effective=None,
               value=None, target=None, basis=None, signal=None):
        if not all(isinstance(x, str) and x.strip() for x in (event, entity, field, observed, source)):
            raise ValueError('Missing receipt metadata')
        request = dict(entity=entity, field=field, observed=observed, action=action, source=source,
                       effective=effective, value=value, target=target, basis=basis, signal=signal)
        if event in self._requests:
            if self._requests[event] != request:
                raise ValueError('Receipt reused with different contents')
            return False
        day = _day(observed)
        if self._latest and day < self._latest:
            raise ValueError('Observation order must be nondecreasing')
        key = entity, field
        reports = self._reports.get(key, ())
        reviews, withdrawn = self._reviews.copy(), self._withdrawn.copy()
        if action == 'report':
            if (source != 'user_statement' or not isinstance(value, str) or not value.strip()
                    or _day(effective) > day or (target, basis, signal) != (None, None, None)):
                raise ValueError('Expected an observed statement without decision labels')
            reports = (*reports, (event, request))
        else:
            if effective is not None or value is not None or not isinstance(target, str):
                raise ValueError('Review cannot insert values or dates')
            visible = {r.event: r for r in self.view(*key)}
            row = visible.get(target)
            if action == 'review':
                if (source != 'user_confirmation' or not row or not basis or row.basis != basis
                        or signal not in ('alias', 'change')):
                    raise ValueError('Unbound review')
                reviews[target] = basis, signal, event
            elif source != 'user_undo' or signal is not None or basis is not None:
                raise ValueError('Expected a scoped withdrawal')
            elif action == 'withdraw' and row:
                withdrawn.add(target)
            elif action == 'revoke':
                linked = next((r for r in visible.values() if r.review == target), None)
                if linked is None:
                    raise ValueError('No active review to revoke')
                reviews[linked.event] = None, 'uncertain', None
            else:
                raise ValueError('Unknown or expired target')
        view, calls = self._project(key, reports, day, reviews, withdrawn)
        payload = dict(request=request, projection=digest(canonical([asdict(r) for r in view]).encode('utf-8')))
        receipt = self.ledger.append_ledger_event(self.kind, payload, source='system', confidence=0.,
                                                  idempotency_key=event, event_id=event)
        self._versions[receipt['event_hash']] = receipt['state_version']
        self._views.setdefault(key, []).append((day, receipt['state_version'], view))
        self._reports[key] = reports
        self._requests[event] = request
        self._reviews, self._withdrawn = reviews, withdrawn
        self._latest = day
        self.comparisons += calls
        return True

    @classmethod
    def replay(cls, events, scorer, *, mode='local'):
        verify_ledger_events(events)
        book = cls(scorer, mode=mode)
        for event in events:
            key = event['event_id']
            if (event['kind'] != cls.kind or event['source'] != 'system' or event['confidence'] != 0.
                    or key != event['idempotency_key'] or not book.submit(key, **event['payload']['request'])
                    or book.ledger.ledger_events[-1]['payload'] != event['payload']):
                raise ValueError('Invalid receipt or projection drift')
        book.ledger.restore_ledger({**book.ledger.ledger_snapshot(), 'ledger_events': list(events),
                                    'ledger_head_hash': events[-1]['event_hash'] if events else ''})
        book.ledger.verify_event_ledger()
        # Replay rebuilt the views in order but issued temporary timestamps and hashes.
        book._versions = {e['event_hash']: e['state_version'] for e in book.ledger.ledger_events}
        return book
