"""Auditable state transitions for model-generated UI revisions."""

from copy import deepcopy
from dataclasses import dataclass, replace
from hashlib import sha256
from typing import Any
from uuid import uuid4

from .generative_ui_protocol import (
    GenerativeUISpec, ensure_valid_ui_spec, find_declared_action, validate_action_interaction,
)
from .research_ui_intent import intent_chain


def _action_context(spec, event):
    payload = event['payload']
    action = find_declared_action(spec, payload['node_id'], payload['action_id'])
    if action.kind != payload['action_kind'] or action.payload != payload['declared_payload']:
        raise GenerativeUISessionError('UI action declaration mismatch')
    validate_action_interaction(action, payload['user_input'])
    return {key: deepcopy(payload[key]) for key in
            ('node_id', 'action_id', 'action_kind', 'declared_payload', 'user_input')}


class GenerativeUISessionError(ValueError):
    """Raised when a UI action or revision is outside the current session state."""


@dataclass(frozen=True)
class GenerativeUIState:
    question: str | None
    spec: GenerativeUISpec
    ui_instance_id: str
    generated_event_id: str
    state_version: int
    pending_action_event_id: str | None = None
    rendered_event_id: str | None = None
    pending_action: dict | None = None
    outcome: dict | None = None
    outcome_event_id: str | None = None
    requires_outcome: bool = False
    parent_intent_event_id: str | None = None


class GenerativeUISession:
    """Bind model UI proposals and user actions into a linear revision chain."""

    def __init__(self, revision_state):
        self.revision_state = revision_state
        self.current: GenerativeUIState | None = None

    @classmethod
    def restore(cls, revision_state, root_instance_id: str):
        """Follow one verified UI chain without replaying actions or storing prompt text."""
        session = cls(revision_state)
        with revision_state._write_lock():
            events = revision_state.state.all_ledger_events()
        roots, children, actions, renders = [], {}, {}, {}
        outcomes, changed = {}, set()
        for i, event in enumerate(events):
            kind = event['kind']
            if kind == 'ui.intent':
                changed.add(event['payload']['action_event_id'])
                continue
            if kind == 'ui.outcome':
                outcomes.setdefault(event['payload']['action_event_id'], []).append((i, event))
                continue
            if kind not in ('ui.generated', 'ui.action', 'ui.rendered'):
                continue
            payload = event['payload']
            if kind == 'ui.generated':
                parent = payload.get('parent_action_event_id')
                if parent is not None:
                    children.setdefault(parent, []).append((i, event))
                elif payload['ui_instance_id'] == root_instance_id:
                    roots.append((i, event))
            else:
                index = actions if kind == 'ui.action' else renders
                index.setdefault(payload['generated_event_id'], []).append((i, event))

        version, previous, expected_receipt = 0, -1, None
        expected_intent = None
        while True:
            if len(roots) != 1:
                raise GenerativeUISessionError('Missing or ambiguous UI revision')
            pos, generation = roots[0]
            body = generation['payload']
            if (pos <= previous or body.get('state_version') != version
                    or body.get('outcome_event_id') != expected_receipt
                    or body.get('intent_event_id') != expected_intent):
                raise GenerativeUISessionError('Invalid UI revision sequence')
            spec = ensure_valid_ui_spec(body['spec'])
            if sha256(spec.to_json().encode('utf-8')).hexdigest() != body['spec_sha256']:
                raise GenerativeUISessionError('UI specification digest mismatch')
            event_id = generation['event_id']
            clicks = actions.get(event_id, [])
            shown = renders.get(event_id, [])
            for offset, event in shown + clicks:
                if offset <= pos or any(event['payload'][key] != body[key]
                                        for key in ('spec_sha256', 'ui_instance_id')):
                    raise GenerativeUISessionError('Invalid UI event binding')
            if len(clicks) > 1 or (clicks and (not shown or shown[0][0] >= clicks[0][0])):
                raise GenerativeUISessionError('Ambiguous or unrendered UI action')
            pending = clicks[0][1]['event_id'] if clicks else None
            latest = intent_chain(events, pending, spec)[1] if pending in changed else None
            context = _action_context(spec, clicks[0][1]) if clicks else None
            receipts = outcomes.get(pending, [])
            required = bool(clicks and clicks[0][1]['payload'].get('requires_outcome', False))
            expected_receipt = receipts[0][1]['event_id'] if receipts else None
            outcome = None
            if receipts:
                offset, receipt = receipts[0]
                outcome = receipt['payload']
                if (len(receipts) != 1 or not clicks or offset <= clicks[0][0]
                        or receipt['source'] != 'system' or type(outcome['applied']) is not bool
                        or outcome['generated_event_id'] != event_id
                        or outcome['ui_instance_id'] != body['ui_instance_id']):
                    raise GenerativeUISessionError('Invalid UI outcome binding')
            if pending not in children:
                session.current = GenerativeUIState(
                    None, spec, body['ui_instance_id'], event_id, version, pending,
                    shown[-1][1]['event_id'] if shown else None, context, deepcopy(outcome),
                    expected_receipt, required, expected_intent,
                )
                return session
            if required and not receipts:
                raise GenerativeUISessionError('UI revision missing required outcome')
            previous = receipts[0][0] if receipts else clicks[0][0]
            expected_intent = latest
            roots = children[pending]
            version += 1

    def begin(self, question: str, spec, *, ui_instance_id: str | None = None):
        if self.current is not None:
            raise GenerativeUISessionError('UI session already has a current revision')
        return self._record_revision(
            question,
            spec,
            ui_instance_id=ui_instance_id,
            parent_action_event_id=None,
            state_version=0,
        )

    def render(self, renderer: str):
        current = self._require_current()
        event = self.revision_state.record_ui_rendered(
            current.spec,
            renderer,
            ui_instance_id=current.ui_instance_id,
            generated_event_id=current.generated_event_id,
        )
        self.current = replace(current, rendered_event_id=event['event_id'])
        return event

    def apply_action(self, node_id: str, action_id: str, user_input: Any = None,
                     *, ui_instance_id: str, action_request_id: str | None = None,
                     requires_outcome: bool = False):
        current = self._require_current()
        if current.ui_instance_id != ui_instance_id:
            raise GenerativeUISessionError('Action refers to a stale UI instance')
        if current.rendered_event_id is None:
            raise GenerativeUISessionError('UI must be rendered before acting')
        if current.pending_action_event_id is not None:
            raise GenerativeUISessionError(
                'The current UI already has an action awaiting a revision'
            )
        event = self.revision_state.record_ui_action(
            current.spec,
            node_id,
            action_id,
            user_input,
            ui_instance_id=current.ui_instance_id,
            generated_event_id=current.generated_event_id,
            action_request_id=action_request_id,
            requires_outcome=requires_outcome,
        )
        self.current = replace(current, pending_action_event_id=event['event_id'],
                               pending_action=_action_context(current.spec, event),
                               requires_outcome=requires_outcome)
        return event

    def record_outcome(self, action_event_id: str, *, applied: bool, state_code: str):
        current = self._require_current()
        if not action_event_id or current.pending_action_event_id != action_event_id:
            raise GenerativeUISessionError('Outcome requires the current pending action')
        event = self.revision_state.record_ui_outcome(
            action_event_id, applied=applied, state_code=state_code)
        self.current = replace(current, outcome=deepcopy(event['payload']), outcome_event_id=event['event_id'])
        return event

    def revise(self, question: str, spec, *, ui_instance_id: str | None = None,
               expected_ledger_head: str | None = None, intent_event_id: str | None = None):
        current = self._require_current()
        if current.pending_action_event_id is None:
            raise GenerativeUISessionError(
                'A UI revision must follow a validated user action'
            )
        if current.requires_outcome and current.outcome_event_id is None:
            raise GenerativeUISessionError('UI action is awaiting an outcome')
        return self._record_revision(
            question,
            spec,
            ui_instance_id=ui_instance_id,
            parent_action_event_id=current.pending_action_event_id,
            state_version=current.state_version + 1,
            expected_ledger_head=expected_ledger_head,
            intent_event_id=intent_event_id,
        )

    def model_context(self):
        current = self._require_current()
        context = {
            'ui_instance_id': current.ui_instance_id,
            'state_version': current.state_version,
            'spec': current.spec.as_dict(),
            'pending_action_event_id': current.pending_action_event_id,
            'pending_action': deepcopy(current.pending_action),
            'outcome': deepcopy(current.outcome),
            'outcome_event_id': current.outcome_event_id,
            'requires_outcome': current.requires_outcome,
        }
        if current.parent_intent_event_id is not None:
            context['parent_intent_event_id'] = current.parent_intent_event_id
        return context

    def _record_revision(self, question, spec, *, ui_instance_id,
                         parent_action_event_id, state_version, expected_ledger_head=None, intent_event_id=None):
        spec = ensure_valid_ui_spec(spec)
        event = self.revision_state.record_ui_generated(
            question,
            spec,
            ui_instance_id=ui_instance_id or uuid4().hex,
            parent_action_event_id=parent_action_event_id,
            state_version=state_version,
            outcome_event_id=self.current.outcome_event_id if self.current else None,
            expected_ledger_head=expected_ledger_head,
            intent_event_id=intent_event_id,
        )
        payload = event['payload']
        self.current = GenerativeUIState(
            question=question,
            spec=spec,
            ui_instance_id=payload['ui_instance_id'],
            generated_event_id=event['event_id'],
            state_version=payload['state_version'],
            parent_intent_event_id=payload.get('intent_event_id'),
        )
        return event

    def _require_current(self):
        if self.current is None:
            raise GenerativeUISessionError('UI session has no generated revision')
        return self.current
