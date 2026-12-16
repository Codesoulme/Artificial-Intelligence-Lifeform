"""Read receipt and selection evidence without authorizing or issuing UI actions."""
from .generative_ui_protocol import find_declared_action
from .research_ui_delivery import delivery_context


def selection_views(session, action):
    """Return parallel event and current evidence for one recorded selection workflow."""
    context = delivery_context(session, action)
    if 'intent_event_id' not in context:
        raise ValueError('Expected an explicit selection history')
    store = session.revision_state
    with store._write_lock():
        if store.state_path is not None and not store.state_path.is_file():
            raise ValueError('Missing selection ledger')
        if store.state.ledger_head_hash != context['ledger_head']:
            raise ValueError('Selection history changed during read')
        events = store.state.all_ledger_events()
    history, current = [], []
    for event in events:
        body = event['payload']
        kind, ref = event['kind'], event['event_id']
        submitted = kind == 'ui.action' and ref == action
        if not submitted and body.get('action_event_id') != action:
            continue
        if submitted or kind == 'ui.intent':
            item = find_declared_action(context['spec'], body['node_id'], body['action_id'])
            if item.kind != 'select' or item.payload != {'intent': item.label}:
                raise ValueError('Expected a selection matching its visible label')
            if submitted and body['declared_payload'] != item.payload:
                raise ValueError('Changed submitted selection')
            field, value = ('submitted' if submitted else 'selected'), item.label
        elif kind == 'ui.delivery':
            field, value = 'notice', body['notice']
        elif kind == 'ui.outcome':
            field, value = 'applied', body['applied']
        else:
            continue
        row = dict(event=ref, field=field, value=value)
        history.append(row)
        if kind != 'ui.intent' or ref == context['intent_event_id']:
            current.append(row.copy())
    latest = [r['value'] for r in current if r['field'] == 'selected']
    if latest != [context['desired']['action']['label']]:
        raise ValueError('Missing current selection evidence')
    return dict(head=context['ledger_head'], action=action, history=history, current=current)
