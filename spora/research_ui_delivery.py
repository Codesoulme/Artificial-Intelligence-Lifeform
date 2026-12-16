"""Synthetic UI delivery experiment. Observations never dispatch an action."""
from copy import deepcopy

from .generative_ui_protocol import find_declared_action
from .generative_ui_session import GenerativeUISessionError
from .research_learned_revision_state import _ui_spec_sha256
from .research_ui_intent import intent_chain, intent_key


def _check_action(session, action_event_id):
    current = session.current
    if (not action_event_id or current is None or not current.requires_outcome
            or current.pending_action_event_id != action_event_id):
        raise GenerativeUISessionError('Expected the current receipt-bound action')
    return current


def _observations(current, events):
    # Called under the ledger write lock, including for stale readers.
    action = current.pending_action_event_id
    found = False
    terminal = None
    notices = set()
    for event in events:
        kind, body = event['kind'], event['payload']
        if kind == 'ui.action' and event['event_id'] == action:
            found = (body.get('requires_outcome') is True
                     and body['generated_event_id'] == current.generated_event_id
                     and body['spec_sha256'] == _ui_spec_sha256(current.spec)
                     and body['ui_instance_id'] == current.ui_instance_id)
        if kind == 'ui.generated' and body.get('parent_action_event_id') == action:
            raise GenerativeUISessionError('Action already revised')
        if kind not in ('ui.delivery', 'ui.outcome') or body.get('action_event_id') != action:
            continue
        if not found or terminal is not None or event['source'] != 'system':
            raise GenerativeUISessionError('Invalid delivery sequence')
        if kind == 'ui.outcome':
            terminal = event['event_id']
            if body != current.outcome:
                raise GenerativeUISessionError('Refresh the UI outcome')
        else:
            notice = body['notice']
            if notice not in ('accepted', 'timeout') or notice in notices:
                raise GenerativeUISessionError('Invalid delivery notice')
            notices.add(notice)
    if not found or terminal != current.outcome_event_id:
        raise GenerativeUISessionError('Refresh the UI action')
    return notices


def observe(session, action_event_id, status, *, state_code=None):
    """Map a synthetic host response to progress or a confirmed terminal receipt."""
    current = _check_action(session, action_event_id)
    if status in ('applied', 'rejected'):
        if not state_code:
            raise GenerativeUISessionError('Missing observed state')
        return session.record_outcome(action_event_id, applied=status == 'applied',
                                      state_code=state_code)
    if status not in ('accepted', 'timeout') or state_code is not None:
        raise GenerativeUISessionError('Invalid progress observation')
    store = session.revision_state
    with store._write_lock():
        _observations(current, store.state.all_ledger_events())
        if current.outcome_event_id is not None:
            raise GenerativeUISessionError('Action already resolved')
        event = store._append_ui_once(
            'ui.delivery', dict(action_event_id=action_event_id, notice=status),
            source='system', idempotency_key=f'ui-delivery:{action_event_id}:{status}')
        if not event['duplicate']:
            store._save()
        return event


def record_intent(session, action_event_id, node_id, action_id, *, request_id, previous):
    """A user-selected target is not another click, an authorization, or an outcome."""
    current = _check_action(session, action_event_id)
    key = intent_key(action_event_id, request_id)
    find_declared_action(current.spec, node_id, action_id)
    payload = dict(action_event_id=action_event_id, request_id=request_id, previous=previous,
                   node_id=node_id, action_id=action_id)
    store = session.revision_state
    with store._write_lock():
        if store.state_path is not None and not store.state_path.is_file():
            raise GenerativeUISessionError('Missing UI intent ledger')
        events = store.state.all_ledger_events()
        _observations(current, events)
        choices, latest = intent_chain(events, action_event_id, current.spec)
        if request_id in choices:
            old = choices[request_id]
            if old['payload'] != payload:
                raise GenerativeUISessionError('Conflicting UI intent retry')
            return dict(deepcopy(old), duplicate=True)
        if latest != previous:
            raise GenerativeUISessionError('Stale UI intent')
        event = store._append_ui_once('ui.intent', payload, source='user_statement', idempotency_key=key)
        if event['duplicate']:
            raise GenerativeUISessionError('Conflicting UI intent key')
        store._save()
        return event


def delivery_context(session, action_event_id):
    """Expose seen notices, not a guessed result or a retry instruction."""
    current = _check_action(session, action_event_id)
    store = session.revision_state
    with store._write_lock():
        events = store.state.all_ledger_events()
        notices = _observations(current, events)
        context = session.model_context()
        choices, latest = intent_chain(events, action_event_id, current.spec)
        if latest is not None:
            body = next(reversed(choices.values()))['payload']
            declared = find_declared_action(current.spec, body['node_id'], body['action_id'])
            context.update(intent_event_id=latest, ledger_head=store.state.ledger_head_hash,
                           desired=dict(node_id=body['node_id'], action=declared.as_dict()))
    return dict(context, accepted_seen='accepted' in notices, timeout_seen='timeout' in notices)


def reconcile_delivery(session, lookup):
    """Query a read-only source for (action, terminal status, state) or None. Never resend."""
    action = session.current.pending_action_event_id if session.current else None
    context = delivery_context(session, action)
    if context['outcome'] is not None:
        return context
    # Do not hold the ledger lock while waiting for the target.
    result = lookup(action)
    if result is not None:
        bound, status, state = result
        if bound != action or status not in ('applied', 'rejected'):
            raise GenerativeUISessionError('Expected a terminal receipt for the current action')
        observe(session, action, status, state_code=state)
    return delivery_context(session, action)
