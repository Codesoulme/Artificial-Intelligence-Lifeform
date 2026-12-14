"""Isolated, event-sourced admission for typed relation observations, not dialogue parsing."""

from dataclasses import dataclass

from .research_revision_ledger import verify_ledger_events
from .research_revision_state import RevisionState


@dataclass(frozen=True)
class Binding:
    event: str
    value: str


class AdmissionTrace:
    """Keep every observation, but only project effective changes into version history."""

    kind = 'synthetic.relation.admission.v1'

    def __init__(self):
        self.ledger = RevisionState()
        self.history = {}
        self.pending = {}
        self.receipts = {}

    def current(self, entity, relation):
        versions = self.history.get((entity, relation))
        return versions[-1] if versions else None

    def _decide(self, key, source, action, value, reference, signal):
        versions = self.history.get(key, [])
        current = versions[-1] if versions else None
        version = current.event if current else None
        if action in ('confirm', 'withdraw'):
            if value is not None or signal is not None or not reference:
                raise ValueError('Review is bound to one original proposal')
            item = self.pending.get(reference)
            if not item or item[0] != key or source != ('user_confirmation' if action == 'confirm' else 'user_undo'):
                return 'unmatched', None
            if action == 'withdraw':
                return 'withdrawn', None
            if item[1] != version:
                return 'expired', None
            return 'confirmed', item[2]
        if action == 'undo':
            if value is not None or signal is not None:
                raise ValueError('Undo cannot supply a replacement value')
            if source != 'user_undo' or reference != version or len(versions) < 2:
                return 'unmatched', None
            return 'restored', versions[-2].value
        if action not in ('observe', 'correct') or not isinstance(value, str) or not value.strip():
            raise ValueError('Expected a nonempty structured observation')
        if reference != version:
            return 'stale', None
        if current and current.value == value:
            return 'repeat', None
        if source != 'user_statement':
            return 'pending', None
        if current is None:
            return ('initial', value) if action == 'observe' else ('missing', None)
        if action != 'correct' or signal != 'change':
            return 'pending', None
        return 'corrected', value

    def submit(self, event, entity, relation, *, source, action, value=None, reference=None, signal=None):
        if (not all(isinstance(x, str) and x.strip() for x in (event, entity, relation, source))
                or (reference is not None and (not isinstance(reference, str) or not reference.strip()))
                or signal not in (None, 'change', 'alias', 'uncertain')):
            raise ValueError('Invalid structured receipt')
        request = dict(entity=entity, relation=relation, source=source, action=action,
                       value=value, reference=reference, signal=signal)
        if event in self.receipts:
            old, status = self.receipts[event]
            if old != request:
                raise ValueError('Conflicting receipt reuse')
            return status
        key = entity, relation
        status, effective = self._decide(key, source, action, value, reference, signal)
        payload = {'request': request, 'status': status, 'effective': effective}
        # The simulated origin is data, never a real user event or a training example.
        self.ledger.append_ledger_event(self.kind, payload, source='system', event_id=event,
                                        idempotency_key=event, confidence=0.)
        if effective is not None:
            self.history.setdefault(key, []).append(Binding(event, effective))
        if status == 'pending':
            self.pending[event] = key, reference, value
        elif status in ('withdrawn', 'confirmed', 'expired'):
            del self.pending[reference]
        self.receipts[event] = request, status
        return status

    @classmethod
    def replay(cls, events):
        verify_ledger_events(events)
        trace = cls()
        for row in events:
            event = row['event_id']
            if (row['kind'] != cls.kind or row['source'] != 'system' or row['confidence'] != 0.
                    or row['idempotency_key'] != event or event in trace.receipts):
                raise ValueError('Unexpected or duplicate simulated receipt')
            trace.submit(event, **row['payload']['request'])
            if trace.ledger.ledger_events[-1]['payload'] != row['payload']:
                raise ValueError('Recorded decision disagrees with replay')
        # Continue from the original timestamps and hashes, not the replay clock.
        trace.ledger.restore_ledger({**trace.ledger.ledger_snapshot(), 'ledger_events': list(events),
                                     'ledger_head_hash': events[-1]['event_hash'] if events else ''})
        trace.ledger.verify_event_ledger()
        return trace
