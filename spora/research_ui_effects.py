"""Rebuild a scoped action-effect index from verified UI observations."""

from dataclasses import dataclass

from .research_source_receipt import canonical_payload, verify_receipt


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


def learn_effects(records, *, catalog, public_key, signer, revoked=()):
    """Use observed effects only. Two conflicting outcomes leave the action unresolved."""
    effects = {}
    seen = {}
    for session, signature in records:
        entry = observation(session, catalog)
        if not verify_receipt(signature, canonical_payload(entry).decode(), public_key=public_key,
                              expected_signer_id=signer, expected_source_kind='tool_receipt'):
            raise ValueError('UI effect receipt mismatch')
        key = entry['action']
        if seen.setdefault(key, entry) != entry:
            raise ValueError('Conflicting evidence for the same action')
        if key in revoked or entry['result']['applied'] is not True:
            continue
        request = entry['request']
        if request['action_kind'] != 'submit' or request['user_input'] is not None:
            raise ValueError('Only fixed submit actions supported')
        payload = request['declared_payload']
        if set(payload) != {'intent'} or not isinstance(payload['intent'], str):
            raise ValueError('Expected a single catalog action')
        state = entry['result']['state_code']
        effects.setdefault(payload['intent'], {}).setdefault(state, set()).add(key)
    entries = sorted((action, next(iter(states))) for action, states in effects.items() if len(states) == 1)
    return EffectIndex(catalog, tuple(entries))
