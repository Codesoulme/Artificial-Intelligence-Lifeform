"""Validate explicit, non-executing choices attached to a receipt-bound UI action."""
import re

from .generative_ui_protocol import find_declared_action


def intent_key(action, request):
    if not isinstance(request, str) or not re.fullmatch(r'[A-Za-z0-9_.:-]{1,80}', request):
        raise ValueError('Invalid UI intent request')
    return f'ui-intent:{action}:{request}'


def intent_chain(events, action, spec):
    """Check the predecessor chain across the active tail and any archived segments."""
    found = closed = False
    choices = {}
    previous = None
    for event in events:
        kind, body = event['kind'], event['payload']
        if kind == 'ui.action' and event['event_id'] == action:
            found = body.get('requires_outcome') is True
        if kind == 'ui.generated' and body.get('parent_action_event_id') == action:
            closed = True
        if kind != 'ui.intent' or body.get('action_event_id') != action:
            continue
        request = body.get('request_id')
        if (not found or closed or event['source'] != 'user_statement'
                or event['idempotency_key'] != intent_key(action, request) or request in choices
                or set(body) != {'action_event_id', 'request_id', 'previous', 'node_id', 'action_id'}
                or body['previous'] != previous):
            raise ValueError('Invalid UI intent history')
        find_declared_action(spec, body['node_id'], body['action_id'])
        choices[request] = event
        previous = event['event_id']
    return choices, previous
