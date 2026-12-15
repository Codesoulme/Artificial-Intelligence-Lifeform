"""Rebuild a scoped action-effect index from verified UI observations."""

from dataclasses import dataclass
from hashlib import sha256

from .research_source_receipt import (
    canonical_payload, create_ed25519_receipt, public_key_fingerprint, verify_receipt,
)


@dataclass(frozen=True)
class EffectIndex:
    catalog: str
    entries: tuple[tuple[str, str], ...]

    def suggest(self, catalog, goal):
        if catalog != self.catalog:
            raise ValueError('UI catalog mismatch')
        matches = [action for action, state in self.entries if state == goal]
        return matches[0] if len(matches) == 1 else None


def observation(session, catalog):
    if not isinstance(catalog, str) or not catalog.strip():
        raise ValueError('Missing UI catalog')
    context = session.model_context()
    receipt = context['outcome']
    if (not context['requires_outcome'] or not receipt or not context['outcome_event_id']
            or receipt['action_event_id'] != context['pending_action_event_id']):
        raise ValueError('Missing UI outcome')
    return {
        'catalog': catalog,
        'instance': context['ui_instance_id'],
        'action': context['pending_action_event_id'],
        'request': context['pending_action'],
        'outcome': context['outcome_event_id'],
        'result': receipt,
        'spec': context['spec'],
    }


def _verified(records, catalog, public_key, signer):
    seen = {}
    for session, signature in records:
        entry = observation(session, catalog)
        if not verify_receipt(signature, canonical_payload(entry).decode(), public_key=public_key,
                              expected_signer_id=signer, expected_source_kind='tool_receipt'):
            raise ValueError('UI effect receipt mismatch')
        key = entry['action']
        if seen.setdefault(key, entry) != entry:
            raise ValueError('Conflicting evidence for the same action')
    return seen


def _summarize(seen, catalog, revoked):
    effects = {}
    for key, entry in seen.items():
        if key in revoked or entry['result']['applied'] is not True:
            continue
        request = entry['request']
        if request['action_kind'] != 'submit' or request['user_input'] is not None:
            raise ValueError('Only fixed submit actions supported')
        payload = request['declared_payload']
        if (set(payload) not in ({'intent'}, {'catalog', 'intent'})
                or payload.get('catalog', catalog) != catalog or not isinstance(payload['intent'], str)):
            raise ValueError('Expected a single catalog action')
        state = entry['result']['state_code']
        effects.setdefault(payload['intent'], {}).setdefault(state, set()).add(key)
    entries = sorted((action, next(iter(states))) for action, states in effects.items() if len(states) == 1)
    return EffectIndex(catalog, tuple(entries))


def learn_effects(records, *, catalog, public_key, signer, revoked=()):
    """Offline snapshot. Use LedgerEffects for a live, revocable decision."""
    records = tuple(records)
    if any(session.revision_state.state_path is not None for session, _ in records):
        return LedgerEffects(records, catalog=catalog, public_key=public_key,
                             signer=signer).snapshot(revoked)
    return _summarize(_verified(records, catalog, public_key, signer), catalog, revoked)


class LedgerEffects:
    """Keep signed observations, but refresh withdrawals on every decision."""

    def __init__(self, records, *, catalog, public_key, signer):
        records = tuple(records)
        if not records:
            raise ValueError('Expected stored observations')
        self.store = records[0][0].revision_state
        if (self.store.state_path is None or not self.store.head_sha256
                or any(s.revision_state is not self.store for s, _ in records)):
            raise ValueError('Expected a single persisted ledger')
        self.catalog = catalog
        self.signer = signer
        self.public_key = public_key
        self._seen = _verified(records, catalog, public_key, signer)
        self._scope = dict(format='spora-ui-withdrawal-v1', catalog=catalog,
                           version=self.store.head_sha256, signer=signer,
                           issuer=public_key_fingerprint(public_key))

    def _target(self, entry):
        return dict(self._scope, action=entry['action'], outcome=entry['outcome'],
                    observation_sha256=sha256(canonical_payload(entry)).hexdigest())

    def _withdrawals(self):
        if not self.store.state_path.is_file():
            raise ValueError('Missing UI ledger')
        events = self.store.state.all_ledger_events()
        outcomes = {e['event_id']: e['payload'] for e in events if e['kind'] == 'ui.outcome'}
        for entry in self._seen.values():
            if outcomes.get(entry['outcome']) != entry['result']:
                raise ValueError('UI evidence not in ledger')
        revoked = {}
        for event in events:
            if event['kind'] != 'ui.effect_withdrawn':
                continue
            payload = event['payload']
            target = payload['target']
            if target['catalog'] != self.catalog:
                continue
            if (not all(target.get(k) == v for k, v in self._scope.items())
                    or not verify_receipt(payload['receipt'], canonical_payload(target).decode(),
                                          public_key=self.public_key, expected_signer_id=self.signer,
                                          expected_source_kind='tool_receipt')):
                raise ValueError('Invalid UI withdrawal authority')
            action = target['action']
            if action in self._seen and target != self._target(self._seen[action]):
                raise ValueError('Conflicting withdrawn observation')
            revoked[action] = event
        return revoked

    def withdraw(self, action, private_key):
        if action not in self._seen or public_key_fingerprint(private_key.public_key()) != self._scope['issuer']:
            raise ValueError('Unauthorized UI withdrawal')
        with self.store._write_lock():
            previous = self._withdrawals().get(action)
            if previous:
                return previous['event_id']
            target = self._target(self._seen[action])
            receipt = create_ed25519_receipt(canonical_payload(target).decode(), source_kind='tool_receipt',
                                             signer_id=self.signer, private_key=private_key)
            key = 'ui-withdraw:' + sha256(canonical_payload(target)).hexdigest()
            event = self.store._append_ui_once('ui.effect_withdrawn', dict(target=target, receipt=receipt),
                                               source='verified_tool', idempotency_key=key)
            if event['duplicate']:
                raise ValueError('Conflicting UI withdrawal key')
            self.store._save()
            return event['event_id']

    def snapshot(self, revoked=()):
        with self.store._write_lock():
            excluded = set(self._withdrawals()).union(revoked)
            return _summarize(self._seen, self.catalog, excluded)

    def suggest(self, catalog, goal):
        return self.snapshot().suggest(catalog, goal)
