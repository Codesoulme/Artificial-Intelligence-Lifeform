"""Synthetic UI delivery experiment. Observations never dispatch an action."""
from copy import deepcopy

from .event_ledger import canonical
from .generative_ui_protocol import find_declared_action
from .generative_ui_session import GenerativeUISessionError
from .research_learned_revision_state import _runtime_id, _ui_spec_sha256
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


def delivery_context(session, action_event_id, *, retry_from=None):
    """Read observations; retry_from is only for a delivery-local UI projection."""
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
        context.update(accepted_seen='accepted' in notices, timeout_seen='timeout' in notices)
        if retry_from is not None:
            if store.state_path is not None and not store.state_path.is_file():
                raise GenerativeUISessionError('Missing UI delivery ledger')
            _check_projection_retry(retry_from, context, events)
        return context


def _check_projection_retry(previous, current, events):
    # A fresh head is usable only for this view, never for signed or external evidence.
    head = previous.get('ledger_head') if isinstance(previous, dict) else None
    # Plain dict equality treats booleans and integers as interchangeable.
    if (not isinstance(head, str) or not head or not current.get('intent_event_id')
            or not current['outcome_event_id']
            or canonical(previous) != canonical(dict(current, ledger_head=head))):
        raise GenerativeUISessionError('Stale UI projection')
    receipts = {}
    for event in reversed(events):
        if event['event_hash'] == head:
            break
        body = event['payload']
        action = body.get('action_event_id')
        if (event['kind'] != 'ui.outcome' or event['source'] != 'system'
                or set(body) != {'action_event_id', 'ui_instance_id', 'generated_event_id',
                                 'applied', 'state_code'}
                or not isinstance(action, str) or not action or action in receipts
                or action == current['pending_action_event_id']
                or body.get('ui_instance_id') == current['ui_instance_id']
                or type(body.get('applied')) is not bool
                or event['idempotency_key'] != f'ui-outcome:{action}'):
            raise GenerativeUISessionError('Unverified UI ledger change')
        _runtime_id(body.get('state_code'), 'UI state code')
        receipts[action] = body
    else:
        raise GenerativeUISessionError('Unknown UI projection head')

    # Only actions still open at the old head can receive an independent result.
    if not receipts:
        return
    matched = set()
    for event in events:
        kind, body = event['kind'], event['payload']
        action = event['event_id']
        if kind == 'ui.action' and action in receipts:
            receipt = receipts[action]
            if (action in matched or event['source'] != 'user_statement'
                    or body.get('requires_outcome') is not True
                    or any(not body.get(key) or body[key] != receipt.get(key)
                           for key in ('generated_event_id', 'ui_instance_id'))):
                raise GenerativeUISessionError('Invalid peer UI action')
            matched.add(action)
        if ((kind == 'ui.outcome' and body.get('action_event_id') in receipts)
                or (kind == 'ui.generated' and body.get('parent_action_event_id') in receipts)):
            raise GenerativeUISessionError('Peer UI action already closed')
        if event['event_hash'] == head:
            break
    if matched != receipts.keys():
        raise GenerativeUISessionError('Missing peer UI action')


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
