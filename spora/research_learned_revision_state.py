"""Runtime bridge from frozen hidden states to bounded revision state."""

from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
from types import SimpleNamespace
import uuid

import torch

from scripts.audit_spora_dialogue_working_state import FrozenTurnFeatures
from spora.research_revision_span_scorer import RevisionSpanScorer, candidate_matrix, decode
from spora.research_revision_spans import RevisionSpan
from spora.research_revision_projection import (
    build_projection, build_provenance_projection, save_projection,
    save_provenance_projection,
)
from spora.research_file_lock import exclusive_file_lock
from spora.research_ui_intent import intent_chain
from spora.research_explicit_facts import validate_explicit_fact
from spora.research_sleep_replay import plan_sleep_replay
from spora.research_revision_persistence import load_revision_state, save_revision_state
from spora.research_source_receipt import verify_receipt
from spora.research_revision_state import (
    FACT_SOURCE_PRIORITY,
    RevisionState,
    TRUSTED_WRITE_SOURCES,
)
from spora.generative_ui_protocol import (
    ensure_valid_ui_spec,
    find_declared_action,
    validate_action_interaction,
)
from spora.language_training import atomic_save


def _validated_ui_spec(value):
    return ensure_valid_ui_spec(value)


def _ui_spec_sha256(spec):
    return hashlib.sha256(spec.to_json().encode('utf-8')).hexdigest()


def _runtime_id(value, label):
    if (
        not isinstance(value, str)
        or re.fullmatch(r'[A-Za-z0-9_.:-]{1,80}', value) is None
    ):
        raise ValueError(f'{label} is invalid')
    return value


class LearnedRevisionState:
    def __init__(self, state, head, thresholds, extractor, *, state_path=None, head_sha256=None,
                 embedding=None, tokenizer=None, association_path=None,
                 provenance_path=None, tensor_primary=False, session_id=None,
                 constraint_slot_router=None):
        self.state, self.head, self.thresholds, self.extractor = state, head, thresholds, extractor
        self.state_path, self.head_sha256 = state_path, head_sha256
        self.session_id = session_id or uuid.uuid4().hex
        self.state.session_id = self.session_id
        self.embedding, self.tokenizer = embedding, tokenizer
        self.association_path = association_path
        self.provenance_path = provenance_path
        self.tensor_primary = tensor_primary
        self.constraint_slot_router = constraint_slot_router
        self.projection = None
        self.provenance_projection = None
        self.revision = 0
        self.notice = None
        if state_path is not None:
            self._load()
        self._rebuild_associations()

    @classmethod
    def from_files(cls, head_path, result_path, model, tokenizer, *, depth=28, state_path=None,
                   tensor_primary=False, session_id=None, constraint_slot_router_dir=None):
        result = __import__('json').loads(Path(result_path).read_text(encoding='utf-8'))
        thresholds = tuple(result['threshold'])
        if len(thresholds) != 4:
            raise ValueError('Learned revision state needs four calibrated thresholds')
        hidden = model.config.hidden_size
        head = RevisionSpanScorer(5 * hidden + 6)
        head.load_state_dict(torch.load(head_path, map_location='cpu', weights_only=True))
        head.eval()
        extractor = FrozenTurnFeatures(SimpleNamespace(base=model), tokenizer, depth=depth, single_sequence=True)
        head_sha256 = hashlib.sha256(Path(head_path).read_bytes()).hexdigest()
        association_path = None
        provenance_path = None
        if state_path is not None:
            association_path = (
                state_path.with_name('learned-revision-associations.pt')
                if state_path.name == 'learned-revision-state.json'
                else state_path.with_name(state_path.stem + '-associations.pt')
            )
            provenance_path = (
                state_path.with_name('learned-revision-provenance.pt')
                if state_path.name == 'learned-revision-state.json'
                else state_path.with_name(state_path.stem + '-provenance.pt')
            )
        constraint_slot_router = None
        if constraint_slot_router_dir is not None:
            from spora.research_constraint_slot_router import (
                ACTION_LABELS,
                FAMILY_LABELS,
                SlotRouter,
            )
            constraint_slot_router = (
                SlotRouter.load(Path(constraint_slot_router_dir) / 'action.pt', ACTION_LABELS),
                SlotRouter.load(Path(constraint_slot_router_dir) / 'family.pt', FAMILY_LABELS),
            )
        return cls(RevisionState(), head, thresholds, extractor, state_path=state_path,
                   head_sha256=head_sha256, embedding=model.get_input_embeddings().weight.detach(),
                   tokenizer=tokenizer, association_path=association_path,
                   provenance_path=provenance_path,
                   tensor_primary=tensor_primary, session_id=session_id,
                   constraint_slot_router=constraint_slot_router)

    def _load(self):
        if self.state_path is None or not self.state_path.exists():
            return
        self.state, revision = load_revision_state(self.state_path, self.head_sha256)
        self.revision = revision
        self.state.session_id = self.session_id

    def _save(self):
        if self.state_path is None:
            return
        self.revision = save_revision_state(
            self.state_path, self.state, self.head_sha256, self.revision,
        )

    @contextmanager
    def _write_lock(self):
        if self.state_path is None:
            yield
            return
        lock_path = self.state_path.with_name(self.state_path.name + '.lock')
        with exclusive_file_lock(lock_path):
            self._refresh_from_disk()
            yield

    def _refresh_from_disk(self):
        if self.state_path is None or not self.state_path.exists():
            return False
        state, revision = load_revision_state(self.state_path, self.head_sha256)
        if revision < self.revision:
            raise ValueError('Invalid or regressed persisted revision number')
        if revision == self.revision:
            return False
        self.state = state
        self.state.session_id = self.session_id
        self.revision = revision
        self._rebuild_associations()
        return True

    def _switch_constraint_scope(self, text):
        from spora.research_topic_scope import infer_topic_scope
        scope = infer_topic_scope(
            text,
            self.state.constraint_lifecycle.current_scope,
        )
        if scope == self.state.constraint_lifecycle.current_scope:
            return

        def mutate():
            current = infer_topic_scope(
                text,
                self.state.constraint_lifecycle.current_scope,
            )
            if current == self.state.constraint_lifecycle.current_scope:
                return
            previous = self.state.constraint_lifecycle.current_scope
            self.state.constraint_lifecycle.switch_scope(current)
            self.state.append_ledger_event(
                'constraint.scope_changed',
                {
                    'old_scope': previous,
                    'new_scope': current,
                },
                source='user_statement',
                idempotency_key=(
                    f'constraint-scope:{self.state.ledger_event_count}:{current}'
                ),
            )
            self._save()

        with self._write_lock():
            mutate()

    def consume_constraint_exceptions(self, *, turn=None):
        def mutate():
            changed = self.state.consume_constraint_exceptions(turn=turn)
            if changed:
                self._save()
            return changed

        with self._write_lock():
            return mutate()

    def observe_fact(self, fact, value, *, source_kind, text='', turn=None):
        def mutate():
            changed = self.state.update_fact(
                fact,
                value,
                source_kind=source_kind,
                text=text,
                turn=turn,
            )
            if changed:
                self._save()
                self.notice = (
                    f'{fact}存在来源冲突，需要确认。'
                    if fact in self.state.fact_conflicts
                    else '事实已更新。'
                )
            return changed

        with self._write_lock():
            return mutate()

    def observe_facts(self, facts, *, source_kind, source_ref=None, turn=None):
        facts = tuple(facts)
        if not facts:
            return {'observed': [], 'facts': {}, 'conflicts': []}
        if source_kind not in FACT_SOURCE_PRIORITY:
            raise ValueError('Unsupported fact source kind')
        facts = tuple(validate_explicit_fact(fact) for fact in facts)

        def mutate():
            before = self.state.snapshot()
            try:
                for fact in facts:
                    self.state.update_fact(
                        fact.fact,
                        fact.value,
                        source_kind=source_kind,
                        text=fact.evidence,
                        turn=turn,
                        source_ref=source_ref,
                    )
                self._save()
            except Exception:
                self.state.restore(before)
                raise
            conflicts = [
                dict(self.state.fact_conflicts[fact.fact])
                for fact in facts
                if fact.fact in self.state.fact_conflicts
            ]
            self.notice = (
                '事实存在来源冲突，需要确认。'
                if conflicts
                else '事实已更新。'
            )
            return {
                'observed': [fact.fact for fact in facts],
                'facts': {
                    fact.fact: self.state.facts.get(fact.fact)
                    for fact in facts
                },
                'conflicts': conflicts,
            }

        with self._write_lock():
            return mutate()

    def run_sleep_replay(self, *, budget=64, after_version=0, commit=True):
        def mutate():
            plan = plan_sleep_replay(
                self.state,
                budget=budget,
                after_version=after_version,
            )
            if commit:
                replay_anchor = (
                    plan['selected_events'][-1]['event_hash']
                    if plan['selected_events'] else ''
                )
                event = self.state.append_ledger_event(
                    'sleep.replay_completed',
                    {
                        'parent_ledger_head_hash': plan['ledger_head_hash'],
                        'budget': plan['budget'],
                        'after_version': plan['after_version'],
                        'summary': plan['summary'],
                        'candidates': [
                            {
                                'candidate_id': candidate['candidate_id'],
                                'kind': candidate['kind'],
                                'status': candidate['status'],
                                'promotable': candidate['promotable'],
                                'evidence_ids': candidate['evidence_ids'],
                            }
                            for candidate in plan['candidates']
                        ],
                    },
                    source='system',
                    idempotency_key=(
                        f'sleep:{replay_anchor}:{budget}:{after_version}'
                    ),
                )
                plan['sleep_event_id'] = event['event_id']
                plan['sleep_event_hash'] = event['event_hash']
                plan['duplicate'] = event['duplicate']
                if not event['duplicate']:
                    self._save()
            return plan

        with self._write_lock():
            return mutate()

    def write_sleep_tensor_candidate(self, plan, output):
        from spora.research_sleep_neural import build_sleep_tensor_candidate
        return build_sleep_tensor_candidate(
            plan,
            self.state,
            self.embedding,
            self.tokenizer,
            output,
        )

    def record_verified_task(self, question, result):
        if not isinstance(question, str) or not question:
            raise ValueError('Verified task question is required')
        if not hasattr(result, 'as_dict'):
            raise ValueError('A structured verified task result is required')

        def mutate():
            payload = {
                'question_sha256': hashlib.sha256(
                    question.encode('utf-8')
                ).hexdigest(),
                **result.as_dict(),
            }
            event = self.state.append_ledger_event(
                'tool.verified_result',
                payload,
                source='verified_tool',
                idempotency_key=(
                    f'verified-tool:{self.state.ledger_event_count}:'
                    f'{payload["question_sha256"]}:{result.verifier}'
                ),
            )
            if not event['duplicate']:
                self._save()
            return event

        with self._write_lock():
            return mutate()

    def _append_ui_once(self, kind, payload, *, source, idempotency_key):
        # The standard fast lookup only covers the active tail of the ledger.
        if self.state.ledger_segments:
            for event in self.state.all_ledger_events():
                if event['idempotency_key'] == idempotency_key:
                    if event['kind'] != kind:
                        raise ValueError('Conflicting archived UI event')
                    return {**deepcopy(event), 'duplicate': True}
        return self.state.append_ledger_event(
            kind, payload, source=source, idempotency_key=idempotency_key)

    def record_ui_generated(self, question, spec, *, source='model_inference',
                            ui_instance_id=None, parent_action_event_id=None,
                            state_version=0, outcome_event_id=None, expected_ledger_head=None,
                            intent_event_id=None):
        if not isinstance(question, str) or not question:
            raise ValueError('UI generation question is required')
        spec = _validated_ui_spec(spec)
        if type(state_version) is not int or state_version < 0:
            raise ValueError('UI state version must be a non-negative integer')
        ui_instance_id = _runtime_id(
            ui_instance_id or uuid.uuid4().hex,
            'UI instance id',
        )
        if parent_action_event_id is not None:
            parent_action_event_id = _runtime_id(
                parent_action_event_id,
                'UI parent action event id',
            )

        def mutate():
            if expected_ledger_head is not None and (
                    not expected_ledger_head or self.state.ledger_head_hash != expected_ledger_head
                    or (self.state_path is not None and not self.state_path.is_file())):
                raise ValueError('Stale UI evidence')
            if parent_action_event_id is None:
                if state_version != 0 or outcome_event_id is not None or intent_event_id is not None:
                    raise ValueError('Initial UI version must be zero')
            else:
                events = self.state.all_ledger_events()
                action = next((e for e in events if e['event_id'] == parent_action_event_id
                               and e['kind'] == 'ui.action'), None)
                if action is None:
                    raise ValueError('Missing parent UI action')
                prior = action['payload']
                receipts = [e['event_id'] for e in events if e['kind'] == 'ui.outcome'
                            and e['payload']['action_event_id'] == parent_action_event_id]
                if prior.get('requires_outcome') and not receipts:
                    raise ValueError('UI action is awaiting an outcome')
                if receipts != ([] if outcome_event_id is None else [outcome_event_id]):
                    raise ValueError('Stale UI outcome reference')
                parent = self._verify_ui_generation_reference(
                    prior['spec_sha256'], prior['ui_instance_id'], prior['generated_event_id'])
                _, latest = intent_chain(events, parent_action_event_id, parent['payload']['spec'])
                if latest != intent_event_id or (latest is not None and not expected_ledger_head):
                    raise ValueError('Missing or stale UI intent reference')
                if state_version != parent['payload']['state_version'] + 1:
                    raise ValueError('Invalid UI revision version')
                if any(e['kind'] == 'ui.generated'
                       and e['payload'].get('parent_action_event_id') == parent_action_event_id
                       and e['payload']['ui_instance_id'] != ui_instance_id for e in events):
                    raise ValueError('UI action already has a revision')
            spec_sha256 = _ui_spec_sha256(spec)
            question_sha256 = hashlib.sha256(
                question.encode('utf-8')
            ).hexdigest()
            payload = {
                'question_sha256': question_sha256,
                'spec_sha256': spec_sha256,
                'format': spec.as_dict()['format'],
                'node_count': spec.node_count(),
                'root_type': spec.root.type,
                'ui_instance_id': ui_instance_id,
                'parent_action_event_id': parent_action_event_id,
                'state_version': state_version,
                'spec': spec.as_dict(),
            }
            if outcome_event_id is not None:
                payload['outcome_event_id'] = outcome_event_id
            if intent_event_id is not None:
                payload['intent_event_id'] = intent_event_id
            event = self._append_ui_once(
                'ui.generated',
                payload,
                source=source,
                idempotency_key=f'ui-generated:{ui_instance_id}',
            )
            if event['duplicate'] and (
                event['payload'].get('spec_sha256') != spec_sha256
                or event['payload'].get('question_sha256') != question_sha256
                or event['payload'].get('parent_action_event_id') != parent_action_event_id
                or event['payload'].get('outcome_event_id') != outcome_event_id
                or event['payload'].get('intent_event_id') != intent_event_id
                or event['payload'].get('state_version') != state_version
            ):
                raise ValueError('UI instance id was reused for different content')
            if not event['duplicate']:
                self._save()
            return event

        with self._write_lock():
            return mutate()

    def record_ui_rendered(self, spec, renderer, *, ui_instance_id,
                           generated_event_id):
        spec = _validated_ui_spec(spec)
        if not isinstance(renderer, str) or not renderer or len(renderer) > 80:
            raise ValueError('UI renderer name is invalid')
        ui_instance_id = _runtime_id(ui_instance_id, 'UI instance id')
        generated_event_id = _runtime_id(
            generated_event_id,
            'UI generated event id',
        )

        def mutate():
            spec_sha256 = _ui_spec_sha256(spec)
            self._verify_ui_generation_reference(
                spec_sha256,
                ui_instance_id,
                generated_event_id,
            )
            event = self._append_ui_once(
                'ui.rendered',
                {
                    'spec_sha256': spec_sha256,
                    'ui_instance_id': ui_instance_id,
                    'generated_event_id': generated_event_id,
                    'renderer': renderer,
                },
                source='system',
                idempotency_key=f'ui-rendered:{ui_instance_id}:{renderer}',
            )
            if (
                event['duplicate']
                and event['payload'].get('spec_sha256') != spec_sha256
            ):
                raise ValueError('Rendered UI instance does not match its generation')
            if not event['duplicate']:
                self._save()
            return event

        with self._write_lock():
            return mutate()

    def record_ui_render_failed(self, spec, renderer, error, *, ui_instance_id,
                                generated_event_id):
        spec = _validated_ui_spec(spec)
        if not isinstance(renderer, str) or not renderer or len(renderer) > 80:
            raise ValueError('UI renderer name is invalid')
        if not isinstance(error, str) or not error:
            raise ValueError('UI render error is required')
        ui_instance_id = _runtime_id(ui_instance_id, 'UI instance id')
        generated_event_id = _runtime_id(
            generated_event_id,
            'UI generated event id',
        )

        def mutate():
            spec_sha256 = _ui_spec_sha256(spec)
            self._verify_ui_generation_reference(
                spec_sha256,
                ui_instance_id,
                generated_event_id,
            )
            event = self.state.append_ledger_event(
                'ui.render_failed',
                {
                    'spec_sha256': spec_sha256,
                    'ui_instance_id': ui_instance_id,
                    'generated_event_id': generated_event_id,
                    'renderer': renderer,
                    'error': error[:1_000],
                },
                source='system',
                idempotency_key=(
                    f'ui-render-failed:{ui_instance_id}:{renderer}:'
                    f'{hashlib.sha256(error.encode("utf-8")).hexdigest()}'
                ),
            )
            if not event['duplicate']:
                self._save()
            return event

        with self._write_lock():
            return mutate()

    def record_ui_validation_failed(self, question, error, raw_output=None):
        if not isinstance(question, str) or not question:
            raise ValueError('UI generation question is required')
        if not isinstance(error, str) or not error:
            raise ValueError('UI validation error is required')
        if raw_output is not None and not isinstance(raw_output, str):
            raise ValueError('UI raw output must be text')
        raw_output = raw_output or ''

        def mutate():
            question_sha256 = hashlib.sha256(
                question.encode('utf-8')
            ).hexdigest()
            output_sha256 = hashlib.sha256(
                raw_output.encode('utf-8')
            ).hexdigest()
            error_sha256 = hashlib.sha256(
                error.encode('utf-8')
            ).hexdigest()
            event = self.state.append_ledger_event(
                'ui.validation_failed',
                {
                    'question_sha256': question_sha256,
                    'output_sha256': output_sha256,
                    'output_chars': len(raw_output),
                    'error': error[:1_000],
                },
                source='model_inference',
                idempotency_key=(
                    f'ui-invalid:{question_sha256}:{output_sha256}:'
                    f'{error_sha256}'
                ),
            )
            if not event['duplicate']:
                self._save()
            return event

        with self._write_lock():
            return mutate()

    def record_ui_action(self, spec, node_id, action_id, user_input=None, *,
                         ui_instance_id, generated_event_id,
                         action_request_id=None, requires_outcome=False):
        if type(requires_outcome) is not bool:
            raise ValueError('Invalid UI outcome requirement')
        spec = _validated_ui_spec(spec)
        action = find_declared_action(spec, node_id, action_id)
        ui_instance_id = _runtime_id(ui_instance_id, 'UI instance id')
        action_request_id = _runtime_id(
            action_request_id or uuid.uuid4().hex,
            'UI action request id',
        )
        generated_event_id = _runtime_id(
            generated_event_id,
            'UI generated event id',
        )
        user_input = validate_action_interaction(action, user_input)
        try:
            encoded = json.dumps(
                user_input,
                ensure_ascii=False,
                sort_keys=True,
                allow_nan=False,
            )
        except (TypeError, ValueError, RecursionError) as error:
            raise ValueError('UI action input must be JSON-safe') from error
        if len(encoded) > 4_096:
            raise ValueError('UI action input is too large')

        def mutate():
            spec_sha256 = _ui_spec_sha256(spec)
            self._verify_ui_generation_reference(
                spec_sha256,
                ui_instance_id,
                generated_event_id,
            )
            # Refresh and check inside the persisted write lock, not just in the UI session.
            related = [e for e in self.state.all_ledger_events()
                       if e['kind'] in ('ui.rendered', 'ui.action')
                       and e['payload'].get('generated_event_id') == generated_event_id]
            if not any(e['kind'] == 'ui.rendered' for e in related):
                raise ValueError('UI must be rendered before acting')
            # One action per generation. Reuse its original key even for pre-v2 archives.
            actions = [e for e in related if e['kind'] == 'ui.action']
            if len(actions) > 1 or (actions and actions[0]['payload']['action_request_id'] != action_request_id):
                raise ValueError('UI already has an action')
            key = actions[0]['idempotency_key'] if actions else f'ui-action-v2:{generated_event_id}'
            event = self._append_ui_once(
                'ui.action',
                {
                    'spec_sha256': spec_sha256,
                    'node_id': node_id,
                    'action_id': action_id,
                    'action_kind': action.kind,
                    'declared_payload': action.payload,
                    'user_input': user_input,
                    'ui_instance_id': ui_instance_id,
                    'generated_event_id': generated_event_id,
                    'action_request_id': action_request_id,
                    'requires_outcome': requires_outcome,
                },
                source='user_statement',
                idempotency_key=key,
            )
            if event['duplicate'] and (
                event['payload'].get('generated_event_id') != generated_event_id
                or event['payload'].get('action_request_id') != action_request_id
                or event['payload'].get('ui_instance_id') != ui_instance_id
                or event['payload'].get('node_id') != node_id
                or event['payload'].get('action_id') != action_id
                or event['payload'].get('user_input') != user_input
                or event['payload'].get('requires_outcome', False) != requires_outcome
            ):
                raise ValueError('UI action request id was reused for another action')
            if not event['duplicate']:
                self._save()
            return event

        with self._write_lock():
            return mutate()

    def record_ui_outcome(self, action_event_id, *, applied, state_code):
        """Record a host observation separately from the request that prompted it."""
        action_event_id = _runtime_id(action_event_id, 'UI action event id')
        state_code = _runtime_id(state_code, 'UI state code')
        if type(applied) is not bool:
            raise ValueError('Expected a confirmed UI outcome')
        with self._write_lock():
            events = self.state.all_ledger_events()
            action = next((e for e in events if e['event_id'] == action_event_id
                           and e['kind'] == 'ui.action'), None)
            if action is None:
                raise ValueError('Unknown UI action')
            payload = {'action_event_id': action_event_id, 'applied': applied, 'state_code': state_code,
                       'generated_event_id': action['payload']['generated_event_id'],
                       'ui_instance_id': action['payload']['ui_instance_id']}
            for e in events:
                if e['kind'] == 'ui.outcome' and e['payload']['action_event_id'] == action_event_id:
                    if e['payload'] != payload:
                        raise ValueError('Conflicting UI outcome')
                    return {**deepcopy(e), 'duplicate': True}
                if e['kind'] == 'ui.generated' and e['payload'].get('parent_action_event_id') == action_event_id:
                    raise ValueError('Cannot attach outcome after UI revision')
            event = self._append_ui_once('ui.outcome', payload, source='system',
                                         idempotency_key=f'ui-outcome:{action_event_id}')
            self._save()
            return event

    def _verify_ui_generation_reference(self, spec_sha256, ui_instance_id,
                                        generated_event_id):
        events = self.state.ledger_events
        event = next(
            (
                candidate
                for candidate in events
                if candidate.get('event_id') == generated_event_id
            ),
            None,
        )
        if event is None and self.state.ledger_segments:
            event = next(
                (
                    candidate
                    for candidate in self.state.all_ledger_events()
                    if candidate.get('event_id') == generated_event_id
                ),
                None,
            )
        if (
            event is None
            or event.get('kind') != 'ui.generated'
            or event.get('payload', {}).get('ui_instance_id') != ui_instance_id
            or event.get('payload', {}).get('spec_sha256') != spec_sha256
        ):
            raise ValueError(
                'UI generation event does not match the instance and spec'
            )
        return event

    def compare_sleep_tensor_candidate(self, plan, current, candidate,
                                       *, language_gate=None, repeats=32):
        from spora.research_sleep_neural import compare_sleep_tensor_candidate
        return compare_sleep_tensor_candidate(
            current,
            candidate,
            plan,
            self.state,
            self.embedding,
            self.tokenizer,
            language_gate=language_gate,
            repeats=repeats,
        )

    def reset(self):
        with self._write_lock():
            self.state.reset()
            self.projection = None
            self.provenance_projection = None
            self.notice = None
            if self.association_path is not None:
                atomic_save({}, self.association_path)
            if self.provenance_path is not None:
                atomic_save({}, self.provenance_path)
            self._save()

    def _rebuild_associations(self):
        if self.embedding is None or self.tokenizer is None or self.association_path is None:
            return
        if (
            self.state.roles
            or self.state.holders
            or self.state.lenders
            or self.state.locations
        ):
            projection, _, _ = build_projection(
                self.embedding, self.tokenizer, self.state.roles, self.state.holders,
                self.state.lenders,
                self.state.locations,
                {
                    key: values[0]
                    for key, values in self.state.location_history.items()
                    if values
                },
            )
            for key, expected in self.state.roles.items():
                query = self.embedding[
                    torch.tensor(self.tokenizer.encode(key, add_special_tokens=False), device=self.embedding.device)
                ].float().mean(0)
                actual, _ = projection.read_label(projection.role_bank, query)
                if actual != expected:
                    raise ValueError(f'Role tensor readback mismatch for {key}: {actual} != {expected}')
            for key, expected in self.state.holders.items():
                query = self.embedding[
                    torch.tensor(self.tokenizer.encode(key, add_special_tokens=False), device=self.embedding.device)
                ].float().mean(0)
                actual, _ = projection.read_label(projection.holder_bank, query)
                if actual != expected:
                    raise ValueError(f'Holder tensor readback mismatch for {key}: {actual} != {expected}')
            for key, expected in self.state.lenders.items():
                query = self.embedding[
                    torch.tensor(self.tokenizer.encode(key, add_special_tokens=False), device=self.embedding.device)
                ].float().mean(0)
                actual, _ = projection.read_label(projection.lender_bank, query)
                if actual != expected:
                    raise ValueError(f'Lender tensor readback mismatch for {key}: {actual} != {expected}')
            for key, expected in self.state.locations.items():
                query = self.embedding[
                    torch.tensor(
                        self.tokenizer.encode(key, add_special_tokens=False),
                        device=self.embedding.device,
                    )
                ].float().mean(0)
                actual, _ = projection.read_label(projection.location_bank, query)
                if actual != expected:
                    raise ValueError(
                        f'Location tensor readback mismatch for {key}: '
                        f'{actual} != {expected}'
                    )
            for key, values in self.state.location_history.items():
                if not values:
                    continue
                query = self.embedding[
                    torch.tensor(
                        self.tokenizer.encode(key, add_special_tokens=False),
                        device=self.embedding.device,
                    )
                ].float().mean(0)
                actual, _ = projection.read_label(
                    projection.location_origin_bank,
                    query,
                )
                if actual != values[0]:
                    raise ValueError(
                        f'Location origin tensor readback mismatch for {key}: '
                        f'{actual} != {values[0]}'
                    )
            self.association_path.parent.mkdir(parents=True, exist_ok=True)
            save_projection(projection, self.association_path)
            self.projection = projection
        else:
            self.projection = None
            atomic_save({}, self.association_path)
        if self.provenance_path is not None:
            if self.state.sources and self.state.timestamps:
                provenance = build_provenance_projection(
                    self.embedding, self.tokenizer, self.state.sources, self.state.timestamps,
                )
                for key, expected in self.state.sources.items():
                    query = self.embedding[
                        torch.tensor(self.tokenizer.encode(key, add_special_tokens=False), device=self.embedding.device)
                    ].float().mean(0)
                    actual, _ = provenance.source.read_label(query)
                    if actual != expected:
                        raise ValueError(f'Source tensor readback mismatch for {key}: {actual} != {expected}')
                for key, expected in self.state.timestamps.items():
                    query = self.embedding[
                        torch.tensor(self.tokenizer.encode(key, add_special_tokens=False), device=self.embedding.device)
                    ].float().mean(0)
                    actual, _ = provenance.temporal.read_label(query)
                    if actual != expected:
                        raise ValueError(f'Time tensor readback mismatch for {key}: {actual} != {expected}')
                self.provenance_path.parent.mkdir(parents=True, exist_ok=True)
                save_provenance_projection(provenance, self.provenance_path)
                self.provenance_projection = provenance
            else:
                self.provenance_projection = None
                atomic_save({}, self.provenance_path)

    @torch.inference_mode()
    def extract_spans(self, text):
        hidden = self.extractor([text])[0].float()[:len(text)]
        features, candidates = candidate_matrix(hidden.half(), text)
        scores = self.head(features.unsqueeze(0), torch.ones(1, len(candidates), dtype=torch.bool))[0]
        selected = decode(scores, candidates, text, self.thresholds)
        return [
            RevisionSpan(kind, candidate.start, candidate.start + candidate.length)
            for kind, candidate in selected
        ]

    @torch.inference_mode()
    def observe(self, text):
        confirm = re.fullmatch(r"(?:确认|接受)第?(\d+)条?(?:候选)?记忆[。！!]?", text)
        if confirm:
            self._confirm_pending(int(confirm.group(1)))
            return
        reject = re.fullmatch(r"(?:拒绝|忽略)第?(\d+)条?(?:候选)?记忆[。！!]?", text)
        if reject:
            self._reject_pending(int(reject.group(1)))
            return
        if (
            re.search(r"撤回|撤销刚才|恢复刚才|退回上一步", text)
            and not re.search(
                r"(?:撤回|取消|撤销|不用|不要).*(?:编号|字数|长度|标点|禁用词|约束)",
                text,
            )
        ):
            self._undo_update()
            return
        self._switch_constraint_scope(text)
        if re.search(r"谁|什么|多少|哪里|哪一|吗|？|\?", text):
            from spora.research_constraint_parser import looks_like_constraint_edit
            if not looks_like_constraint_edit(text):
                return
        before_constraints = (
            dict(self.state.constraint_active),
            {family: list(values) for family, values in self.state.constraint_revoked.items()},
        )
        self._apply_spans(text, self.extract_spans(text))
        after_constraints = (
            dict(self.state.constraint_active),
            {family: list(values) for family, values in self.state.constraint_revoked.items()},
        )
        if before_constraints == after_constraints:
            self._apply_neural_constraint_fallback(text)

    def _apply_neural_constraint_fallback(self, text):
        if self.constraint_slot_router is None or self.embedding is None or self.tokenizer is None:
            return
        from spora.research_constraint_parser import looks_like_constraint_edit
        if not looks_like_constraint_edit(text):
            return
        from spora.research_constraint_slot_router import (
            apply_slot_edit,
            reconcile_action,
            reconcile_family,
        )
        action_router, family_router = self.constraint_slot_router
        action = reconcile_action(
            text,
            action_router.route(self.embedding, self.tokenizer, text) or 'general',
        )
        family = reconcile_family(
            text,
            family_router.route(self.embedding, self.tokenizer, text) or 'general',
        )

        def mutate():
            before = self.state.snapshot()
            state = self.state.constraint_state()
            if not apply_slot_edit(text, state, action, family):
                return
            self.state.constraint_active = dict(state.active)
            self.state.constraint_revoked = {
                family_name: list(values)
                for family_name, values in state.revoked.items()
            }
            self.state.history.append(before)
            del self.state.history[:-8]
            self._save()
            self.notice = '记住了。'

        with self._write_lock():
            mutate()

    def observe_source(self, text, spans, *, source_kind, receipt=None, receipt_key=None,
                       receipt_public_key=None, expected_signer_id=None, signer_registry=None):
        if source_kind not in TRUSTED_WRITE_SOURCES:
            self._verify_source_receipt(
                text,
                source_kind=source_kind,
                receipt=receipt,
                receipt_key=receipt_key,
                receipt_public_key=receipt_public_key,
                expected_signer_id=expected_signer_id,
                signer_registry=signer_registry,
            )
            with self._write_lock():
                proposals = self.state.queue_proposals(
                    text, spans, source_kind=source_kind,
                    source_receipt=receipt,
                )
                if proposals:
                    self._save()
                    self.notice = '已保存为待确认记忆。'
            return
        if source_kind != 'user_statement':
            raise ValueError('Only user statements can directly apply source spans')
        self._apply_spans(text, spans)

    def _verify_source_receipt(self, text, *, source_kind, receipt=None, receipt_key=None,
                               receipt_public_key=None, expected_signer_id=None,
                               signer_registry=None):
        if receipt is not None:
            valid = (
                signer_registry.verify(receipt, text, expected_source_kind=source_kind)
                if signer_registry is not None
                else verify_receipt(
                    receipt,
                    text,
                    key=receipt_key,
                    public_key=receipt_public_key,
                    expected_source_kind=source_kind,
                    expected_signer_id=expected_signer_id,
                )
            )
            if not valid:
                raise ValueError('Source receipt is invalid or belongs to different content')
        if source_kind == 'tool_receipt' and receipt is None:
            raise ValueError('Tool receipt source requires an integrity receipt')

    def observe_external_text(self, text, *, source_kind, receipt=None, receipt_key=None,
                              receipt_public_key=None, expected_signer_id=None,
                              signer_registry=None):
        if source_kind in TRUSTED_WRITE_SOURCES:
            raise ValueError('External text requires an untrusted source kind')
        spans = self.extract_spans(text)
        self.observe_source(
            text,
            spans,
            source_kind=source_kind,
            receipt=receipt,
            receipt_key=receipt_key,
            receipt_public_key=receipt_public_key,
            expected_signer_id=expected_signer_id,
            signer_registry=signer_registry,
        )
        return spans

    def observe_external_bundle(self, texts, *, source_kind, facts=(), receipt=None,
                                receipt_key=None, receipt_public_key=None,
                                expected_signer_id=None, signer_registry=None,
                                source_ref=None):
        texts = (texts,) if isinstance(texts, str) else tuple(texts)
        if not texts or not all(isinstance(text, str) and text for text in texts):
            raise ValueError('External bundle text is required')
        if source_kind in TRUSTED_WRITE_SOURCES:
            raise ValueError('External bundles require an untrusted source kind')
        if receipt is not None and len(texts) != 1:
            raise ValueError('Signed source receipts support one text block')
        self._verify_source_receipt(
            texts[0],
            source_kind=source_kind,
            receipt=receipt,
            receipt_key=receipt_key,
            receipt_public_key=receipt_public_key,
            expected_signer_id=expected_signer_id,
            signer_registry=signer_registry,
        )
        facts = tuple(validate_explicit_fact(fact) for fact in facts)
        spans = tuple(self.extract_spans(text) for text in texts)

        def mutate():
            before = self.state.snapshot()
            ledger_before = self.state.ledger_snapshot()
            try:
                proposals = []
                for text, text_spans in zip(texts, spans, strict=True):
                    proposals.extend(self.state.queue_proposals(
                        text,
                        text_spans,
                        source_kind=source_kind,
                        source_receipt=receipt,
                    ))
                for fact in facts:
                    self.state.update_fact(
                        fact.fact,
                        fact.value,
                        source_kind=source_kind,
                        text=fact.evidence,
                        source_ref=source_ref,
                    )
                if proposals or facts:
                    self._save()
            except Exception:
                self.state.restore(before)
                self.state.restore_ledger(ledger_before)
                raise
            conflicts = [
                dict(self.state.fact_conflicts[fact.fact])
                for fact in facts
                if fact.fact in self.state.fact_conflicts
            ]
            self.notice = (
                '事实存在来源冲突，需要确认。'
                if conflicts
                else '已保存为待确认记忆。'
                if proposals
                else '事实已更新。'
                if facts
                else None
            )
            return {
                'spans': spans,
                'proposals': proposals,
                'facts': {
                    'observed': [fact.fact for fact in facts],
                    'facts': {
                        fact.fact: self.state.facts.get(fact.fact)
                        for fact in facts
                    },
                    'conflicts': conflicts,
                },
            }

        with self._write_lock():
            return mutate()

    def _apply_spans(self, text, spans):
        def mutate():
            before = self.state.snapshot()
            ledger_before = self.state.ledger_snapshot()
            history_length = len(self.state.history)
            try:
                self.state.observe_spans(text, spans)
                if self.state.snapshot() == before:
                    return
                self._rebuild_associations()
                self._save()
                self.notice = (
                    (
                        f'已改：{self.state.time_value}。'
                        if re.search(r"改成|改为|改到|调整为", text)
                        else f'已记：{self.state.time_value}。'
                    )
                    if before.get('time_value') != self.state.time_value
                    else '已改。'
                    if re.search(r"取消|改成|改为|改由|不再负责|不再管", text)
                    else '记住了。'
                )
            except Exception:
                self.state.restore(before)
                self.state.restore_ledger(ledger_before)
                del self.state.history[history_length:]
                raise

        with self._write_lock():
            mutate()

    def _undo_update(self):
        def mutate():
            changed = self.state.undo()
            self.notice = '已撤回刚才的更新。' if changed else '没有可撤回的更新。'
            if changed:
                self._rebuild_associations()
                self._save()

        with self._write_lock():
            mutate()

    def _confirm_pending(self, candidate_id):
        with self._write_lock():
            changed = self.state.confirm_pending(candidate_id)
            if changed:
                self._rebuild_associations()
                self.notice = '已确认候选记忆。'
            else:
                self.notice = '候选记忆不存在或已经过期。'
            self._save()

    def _reject_pending(self, candidate_id):
        with self._write_lock():
            changed = self.state.reject_pending(candidate_id)
            self.notice = '已拒绝候选记忆。' if changed else '候选记忆不存在。'
            self._save()

    def _tensor_answer(self, question):
        if self.embedding is None or self.tokenizer is None:
            return None
        if re.search(
            r"最初是谁交给|最早是谁交给|如果.*(?:还给|退回|交回)|"
            r"最早.*时间|最初.*时间|原来的时间",
            question,
        ):
            return None

        def query_vector(text):
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            if not ids:
                return None
            return self.embedding[torch.tensor(ids, device=self.embedding.device)].float().mean(0)

        if re.search(r"之前|原来|上一版|以前|上一个|上一次", question):
            return None
        if re.search(r"具体什么时间|现实时间|墙上时间|UTC", question):
            return None

        event = self.state.latest_event(question)
        if event is not None and self.provenance_projection is not None:
            query = query_vector(event['key'])
            if query is not None:
                if re.search(r"来源|来自哪|谁告诉|谁说的", question):
                    label, confidence = self.provenance_projection.source.read_label(query)
                    if confidence >= .9:
                        return f'{label}。'
                if re.search(r"什么时候|哪一次更新|哪次更新|第几次", question):
                    label, confidence = self.provenance_projection.temporal.read_label(query)
                    if confidence >= .9:
                        return f'{label}。'
        if self.projection is None:
            return None

        location_fallback = re.search(r"如果.*?没有.*?(?:回|去)哪里找", question)
        if "在哪" in question or location_fallback:
            item = next(
                (
                    key for key in self.state.locations
                    if key in question
                ),
                self.state.location_focus if location_fallback else None,
            )
            if item is not None:
                query = query_vector(item)
                if query is not None:
                    bank = (
                        self.projection.location_origin_bank
                        if location_fallback
                        else self.projection.location_bank
                    )
                    place, confidence = self.projection.read_label(bank, query)
                    if confidence >= .9:
                        return f'{place}。'

        if "负责什么" in question or "谁负责" in question or "分工" in question:
            focus_requested = any(pronoun in question for pronoun in ('她', '他', '她们', '他们'))
            explicit = next((name for name in self.state.names if name in question), None)
            subject = self.state.role_focus if focus_requested else explicit
            rows = []
            for task in self.state.roles:
                query = query_vector(task)
                if query is None:
                    return None
                name, confidence = self.projection.read_label(self.projection.role_bank, query)
                if confidence < .9 or (subject is not None and name != subject):
                    continue
                rows.append(f'{name}{task}')
            return '，'.join(rows) + '。' if rows else None

        if "谁借出" in question or "谁交给" in question:
            for item in self.state.lenders:
                if item not in question:
                    continue
                query = query_vector(item)
                if query is None:
                    return None
                name, confidence = self.projection.read_label(self.projection.lender_bank, query)
                if confidence >= .9:
                    return f'{name}。'
            return None
        for item in self.state.holders:
            if item not in question:
                continue
            query = query_vector(item)
            if query is None:
                return None
            name, confidence = self.projection.read_label(self.projection.holder_bank, query)
            if confidence >= .9:
                return f'{name}。'
        return None

    def answer(self, question):
        explicit_state_query = bool(re.search(
            r"复述|现在谁负责|谁负责什么|谁不再负责|谁拿着|"
            r"现在.*(?:时间|地点|安排)|原来|上一版|以前|"
            r"不要出现|只回复|只给.*数字|回答必须.*问句|说明你.*检查|"
            r"换一种说法复述|更短的话复述|改成一句提醒|"
            r"过去.*现在.*计划|请用.*编号",
            question,
        ))
        if self.notice is not None and not explicit_state_query:
            notice, self.notice = self.notice, None
            return notice
        if explicit_state_query:
            self.notice = None
        if self.state_path is not None:
            with self._write_lock():
                pass
        clarification = self.state.clarification(question)
        if clarification is not None:
            return clarification
        if self.tensor_primary:
            result = self._tensor_answer(question)
            if result is not None:
                return result
        return self.state.answer(question)
