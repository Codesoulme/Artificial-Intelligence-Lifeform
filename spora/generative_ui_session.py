"""Auditable state transitions for model-generated UI revisions."""

from dataclasses import dataclass, replace
from typing import Any
from uuid import uuid4

from .generative_ui_protocol import GenerativeUISpec, ensure_valid_ui_spec


class GenerativeUISessionError(ValueError):
    """Raised when a UI action or revision is outside the current session state."""


@dataclass(frozen=True)
class GenerativeUIState:
    question: str
    spec: GenerativeUISpec
    ui_instance_id: str
    generated_event_id: str
    state_version: int
    pending_action_event_id: str | None = None
    rendered_event_id: str | None = None


class GenerativeUISession:
    """Bind model UI proposals and user actions into a linear revision chain."""

    def __init__(self, revision_state):
        self.revision_state = revision_state
        self.current: GenerativeUIState | None = None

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
                     *, ui_instance_id: str, action_request_id: str | None = None):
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
        )
        self.current = replace(current, pending_action_event_id=event['event_id'])
        return event

    def revise(self, question: str, spec, *, ui_instance_id: str | None = None):
        current = self._require_current()
        if current.pending_action_event_id is None:
            raise GenerativeUISessionError(
                'A UI revision must follow a validated user action'
            )
        return self._record_revision(
            question,
            spec,
            ui_instance_id=ui_instance_id,
            parent_action_event_id=current.pending_action_event_id,
            state_version=current.state_version + 1,
        )

    def model_context(self):
        current = self._require_current()
        return {
            'ui_instance_id': current.ui_instance_id,
            'state_version': current.state_version,
            'spec': current.spec.as_dict(),
            'pending_action_event_id': current.pending_action_event_id,
        }

    def _record_revision(self, question, spec, *, ui_instance_id,
                         parent_action_event_id, state_version):
        spec = ensure_valid_ui_spec(spec)
        event = self.revision_state.record_ui_generated(
            question,
            spec,
            ui_instance_id=ui_instance_id or uuid4().hex,
            parent_action_event_id=parent_action_event_id,
            state_version=state_version,
        )
        payload = event['payload']
        self.current = GenerativeUIState(
            question=question,
            spec=spec,
            ui_instance_id=payload['ui_instance_id'],
            generated_event_id=event['event_id'],
            state_version=payload['state_version'],
        )
        return event

    def _require_current(self):
        if self.current is None:
            raise GenerativeUISessionError('UI session has no generated revision')
        return self.current
