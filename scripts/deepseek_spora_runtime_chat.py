"""Local DeepSeek/SPORA route-and-answer entry point.

The router is experimental: it uses learned frozen-feature gates and refuses
ambiguous or unsupported requests. It never fabricates a memory address from
an external answer table.
"""
import argparse
import atexit
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'runs/open-base-deps'))

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from scripts.deepseek_addressed_read import closed_think_inputs
from scripts.deepseek_learned_name_span import single_span_mask
from scripts.deepseek_named_binding_probe import pooled, predict
from scripts.deepseek_observation_value_probe import pool
from scripts.deepseek_pooled_address import extract
from spora.structural_entities import known_entity_in_question
from spora.structural_journal import (
    append_event as append_structural_event,
    ensure_journal,
    event_kind,
    journal_path,
    load_journal,
)
from spora.structural_snapshot import (
    cleanup_generations,
    load_manifest as load_profile_manifest,
    publish_manifest,
)
from spora.structured_recall import (
    fact_relevance,
    identity_matches,
    relation_label_match,
)
from spora.value_vocabulary import VALUE_WORDS as WORDS
from scripts.deepseek_spora_composed_router_answer_eval import _memory_args
from scripts.deepseek_spora_memory_answer_distill import SOURCE_CHECKPOINT
from scripts.deepseek_spora_recalibrate_name_router import OUTPUT as ROUTER
from scripts.deepseek_spora_gate_fresh_intent_audit import KNOWN
from scripts.deepseek_named_binding_migrate import OUTPUT as NAMED
from scripts.deepseek_local_baseline import MODEL, WEIGHT_SHA, sha
from scripts.deepseek_temporal_intent_router import TRAIN
from scripts.spora_event_scan_selector import select_event
from scripts.spora_unknown_state_probe import fresh_controlled_state
from spora.current_memory_status import current_memory_status
from spora.chat_template_text import render_chat_text
from spora.generation_trace import GenerationTrace, witness_value
from spora.runtime_binding import create_binding, load_binding, save_binding, verify_binding
from spora.trace_witness import SubprocessWitness
from spora.event_ledger import digest
from spora.candidate_feedback import (
    parse_candidate_command,
    parse_candidate_selection,
)
from spora.free_adapter import load_free_adapter_bundle, resolve_module
from spora.growing import load, query
from spora.integrated_checkpoint import (
    IntegratedSPORARuntime,
    load_integrated,
    replacement_feature_variant_sha256,
)
from spora.named_address import address_basis_sha256, feature_files_sha256
from spora.internal_memory import observe_sourced
from spora.observation_candidate import (ObservationCandidate, calibrated_write_guard,
                                          write_guard)
from spora.memory_output import (
    EvidenceCopyLogitsProcessor,
    MemoryOutputAdapter,
    MemorySequenceLogitsProcessor,
)
from spora.structure_transfer import SPORALayerBlend, SPORALayerReplacement
from spora.working_checkpoint_lock import lock_working_checkpoint
from spora.durable import RevisionConflict
from spora.natural_write_heads import load_natural_write_heads
from spora.numeric_policy import configure_cuda_reduction_precision
from spora.provenance import (
    VALID_MODES as PROVENANCE_MODES,
    formation_facts,
    is_provenance_question,
    provenance_response_intent,
    render_provenance_facts,
    select_provenance_facts,
)
from spora.provenance_memory import ProvenanceMemory
from spora.provenance_usage import provenance_usage
from spora.structured_text_memory import (StructuredTextMemoryCodec, StructuredTextMemoryState,
                                          StructuredTextWriteGate)
from spora.structured_text_output import (StructuredFactSuffixDecoder, StructuredMemoryTextDecoder,
                                          contains_fact_tokens)
from spora.identity_read_guard import ConsensusIdentityReadGuard
from spora.identity_steering import is_self_expression_question
from spora.temporal_agreement import TemporalAgreement
from spora.value_experience import ValueExperienceStore
from spora.value_outcome_command import parse_outcome_command

CHECKPOINT = ROOT/'runs/deepseek-spora-memory-output-integrated-v5-20261111/individual-with-output-adapter.pt'
WORKING_CHECKPOINT = ROOT/'runs/spora-runtime-individual/individual.pt'
TEMPORAL = ROOT/'runs/deepseek-spora-temporal-gate-train-20261111/temporal.pt'
READ_INTENT_RECOVERY_FLOOR = 2.0
INTENT = ROOT/'runs/deepseek-spora-read-intent-gate-v4-20261111'
ENTITY = ROOT/'runs/deepseek-spora-single-entity-gate-v2-20261111'
MEMORY_DOMAIN_ANCHORS = ('饮品', '饮料', '喝', '饮用')
PAST_TIME_MARKERS = (
    '以前', '过去', '原来', '原先', '之前', '曾经', '历史', '先前',
    '早先', '较早', '最初', '早期', '改口以前', '改口前', '变更前', '更正前',
    '修改前', '更改前', '变动前', '变更以前', '更正之前',
)
CURRENT_TIME_MARKERS = ('现在', '目前', '当下', '此刻', '眼下', '当前', '最新')
UNSUPPORTED_BEVERAGE_ATTRIBUTES = ('什么颜色', '何种颜色', '哪种颜色', '多少钱', '什么价格', '价格是多少')
LATER_TIME_MARKERS = (
    '后来', '之后', '以后', '更新后', '变更以后', '后续', '修改完成后', '将来',
    '后来的', '更新完成后', '更正以后', '再往后', '再往后的',
)
# Free chat injects no role, name, mission, or personality by default.
# Provenance is retrieved only when the question asks about formation facts.
FREE_SYSTEM_PROMPT = ''
MAX_FREE_HISTORY_CHARS = 6_000
DEFAULT_PROVENANCE_MEMORY = (
    ROOT / 'runs/research/deepseek-provenance-memory-v1/provenance-memory.pt'
)
OBSERVATION_SOURCES = ('direct', 'report', 'inference', 'simulation')


def prepare_structural_profile(source, profile):
    source = Path(source)
    profile = Path(profile)
    if source.resolve() == profile.resolve():
        return profile
    if not profile.exists():
        profile.parent.mkdir(parents=True, exist_ok=True)
        temporary = profile.with_name(
            f'.{profile.name}.{os.getpid()}.tmp'
        )
        try:
            shutil.copy2(source, temporary)
            os.replace(temporary, profile)
        finally:
            if temporary.exists():
                temporary.unlink()
    checkpoint_sha = sha(profile)
    ensure_journal(profile, checkpoint_sha)
    return profile


def structural_profile_status(chat):
    checkpoint = chat._active_checkpoint_path()
    pointer = Path(
        getattr(chat, 'profile_pointer_path', checkpoint)
    )
    journal = getattr(chat, 'structural_journal_path', None)
    return {
        'profile': str(pointer),
        'active_checkpoint': str(checkpoint),
        'checkpoint_sha256': sha(checkpoint),
        'journal': None if journal is None else str(journal),
        'journal_sha256': (
            None if journal is None or not Path(journal).exists()
            else sha(Path(journal))
        ),
        'journal_events': int(
            getattr(chat, 'structural_journal_events', 0)
        ),
        'state_cursor': chat.state.cursor,
        'pages': len(chat.state.pages),
        'snapshot_generation': int(
            getattr(chat, 'structural_manifest_generation', 0)
        ),
        'manifest_sha256': getattr(
            chat,
            'structural_manifest_sha256',
            None,
        ),
        'snapshot_every': int(
            getattr(chat, 'structural_snapshot_every', 0)
        ),
        'snapshot_keep': int(
            getattr(chat, 'structural_snapshot_keep', 2)
        ),
    }


def parse_structural_observe_command(text):
    if not isinstance(text, str):
        return None
    if not text.startswith('/observe'):
        return None
    parts = text.split()
    if len(parts) not in (3, 4) or parts[0] != '/observe':
        raise ValueError('Use /observe KEY VALUE [SOURCE]')
    try:
        key = int(parts[1])
    except ValueError as error:
        raise ValueError('Observation key must be an integer') from error
    if key < 0:
        raise ValueError('Observation key must be nonnegative')
    value_text = parts[2]
    if value_text.isdigit():
        value = int(value_text)
    elif value_text in WORDS:
        value = WORDS.index(value_text)
    else:
        raise ValueError('Observation value must be an index or canonical word')
    source = parts[3] if len(parts) == 4 else 'direct'
    if source not in OBSERVATION_SOURCES:
        raise ValueError('Observation source is unsupported')
    return key, value, source, 1.0


def parse_structured_write_command(text):
    if not isinstance(text, str):
        return None
    if text == '/structured':
        raise ValueError('Use /structured KEY IDENTITY FACT [QUERY]')
    if not text.startswith('/structured '):
        return None
    parts = text.split()
    if len(parts) not in (4, 5) or parts[0] != '/structured':
        raise ValueError(
            'Use /structured KEY IDENTITY FACT [QUERY]'
        )
    try:
        key = int(parts[1])
    except ValueError as error:
        raise ValueError('Structured key must be an integer') from error
    if key < 0:
        raise ValueError('Structured key must be nonnegative')
    return {
        'key': key,
        'identity_text': parts[2],
        'fact_text': parts[3],
        'query_text': parts[4] if len(parts) == 5 else None,
    }


def parse_structured_read_command(text):
    if not isinstance(text, str) or not text.startswith('/structured-read'):
        return None
    parts = text.split()
    if len(parts) != 2 or parts[0] != '/structured-read':
        raise ValueError('Use /structured-read KEY')
    try:
        key = int(parts[1])
    except ValueError as error:
        raise ValueError('Structured key must be an integer') from error
    if key < 0:
        raise ValueError('Structured key must be nonnegative')
    return key


def parse_structured_relation_write_command(text):
    if not isinstance(text, str) or not text.startswith('/structured-relation '):
        return None
    parts = text.split()
    replace_existing = False
    if parts and parts[-1] == '--replace':
        replace_existing = True
        parts = parts[:-1]
    if len(parts) not in (5, 6) or parts[0] != '/structured-relation':
        raise ValueError(
            'Use /structured-relation ENTITY RELATION IDENTITY FACT '
            '[QUERY] [--replace]'
        )
    try:
        entity = int(parts[1])
    except ValueError as error:
        raise ValueError('Structured entity must be an integer') from error
    if entity < 0:
        raise ValueError('Structured entity must be nonnegative')
    return {
        'entity': entity,
        'relation': parts[2],
        'identity_text': parts[3],
        'fact_text': parts[4],
        'query_text': parts[5] if len(parts) == 6 else None,
        'replace_existing': replace_existing,
        'retain_previous': replace_existing,
    }


def parse_structured_relation_read_command(text):
    if not isinstance(text, str) or not text.startswith('/structured-relation-read'):
        return None
    parts = text.split()
    if len(parts) not in (3, 4) or parts[0] != '/structured-relation-read':
        raise ValueError(
            'Use /structured-relation-read ENTITY RELATION [REVISION]'
        )
    try:
        entity = int(parts[1])
        revision = int(parts[3]) if len(parts) == 4 else None
    except ValueError as error:
        raise ValueError('Entity and revision must be integers') from error
    if entity < 0 or (revision is not None and revision < 1):
        raise ValueError('Entity or revision is invalid')
    return entity, parts[2], revision


def constrain_temporal_intent(question, predicted, *, preserve_abstain=False):
    """Require explicit temporal evidence before selecting a historical page."""
    if not isinstance(question, str) or predicted not in (0, 1, 2, 3) or type(preserve_abstain) is not bool:
        raise ValueError('Temporal constraint inputs are invalid')
    if preserve_abstain and predicted == 3:
        return 3
    has_past = any(marker in question for marker in PAST_TIME_MARKERS)
    has_later = any(marker in question for marker in LATER_TIME_MARKERS)
    if has_past and has_later:
        return 3
    if has_past:
        return 1
    if has_later:
        return 2
    if any(marker in question for marker in CURRENT_TIME_MARKERS):
        return 0
    if predicted in (1, 2):
        return 0
    return predicted


def _supported_beverage_evidence(logits, value_count):
    """Only finite-symbol values with a defined beverage vocabulary can be used."""
    if (not isinstance(logits, torch.Tensor) or logits.ndim != 2 or logits.shape != (1, value_count)
            or not bool(torch.isfinite(logits).all())):
        raise ValueError('Invalid native memory output evidence')
    return int(logits.argmax(-1)[0]) < len(WORDS)


def _prepare_memory_read(organism, state, key, mode, event_time):
    """Derive layer read arguments and output evidence from one selection.

    This couples the inputs, but does not prove that the neural reader and
    output evidence agree, or that the selected event is factually correct.
    """
    if mode not in ('current', 'past', 'later'):
        raise ValueError('Unsupported memory mode')
    if mode == 'current' and event_time is not None:
        raise ValueError('Current memory must not select a historical event')
    if mode != 'current' and (type(event_time) is not int or event_time < 0):
        raise ValueError('Historical memory requires an event time')
    event = 0 if event_time is None else event_time
    args = _memory_args(organism, state, {'key': key, 'intent': mode, 'event_time': event})
    device = next(organism.parameters()).device
    keys = torch.tensor([key], dtype=torch.long, device=device)
    modes = torch.zeros_like(keys) if mode == 'current' else torch.ones_like(keys)
    times = torch.full_like(keys, event)
    return args, query(organism, state, keys, modes, times)


def _select_effective_memory_event(organism, state, key, mode):
    if mode not in ('current', 'past', 'later'):
        raise ValueError('Unsupported memory mode')
    if mode == 'current':
        return None
    if state.cursor < 1:
        return {'status': 'abstain', 'reason': 'no_observed_events'}
    order = 'effective_previous' if mode == 'past' else 'effective_latest'
    return select_event(
        organism,
        state,
        key,
        order,
        as_of=state.cursor - 1,
    )


class SporaChat:
    def __init__(self, base, tokenizer, decoder, organism, state, gates, working_sha256=None,
                 natural_write_heads=None, value_store=None,
                 free_output_adapter=None, free_layer_adapters=None,
                 free_projection_adapters=None):
        self.base, self.tokenizer, self.decoder = base, tokenizer, decoder
        self.organism, self.state = organism, state
        self._working_sha256 = working_sha256
        self.natural_write_heads = natural_write_heads
        self.value_store = value_store
        self.reflection_evidence_policy = 'feedback_only'
        self.free_history = []
        self.last_value_experience_id = None
        self.last_value_reflection = ''
        self.last_value_reflection_packet = None
        self.last_candidates = []
        self.last_candidate_index = None
        self.last_candidate_experience_id = None
        self.provenance_memory = None
        self.last_provenance_facts = []
        self.last_provenance_evidence = []
        self.last_provenance_copy_ids = []
        self.last_provenance_seed_ids = []
        self.last_provenance_route = 'off'
        self.last_structural_evidence = None
        self.free_output_adapter = free_output_adapter
        self.free_layer_adapters = dict(free_layer_adapters or {})
        self.free_projection_adapters = dict(
            free_projection_adapters or {}
        )
        self.router, self.entity_data, self.intent_data, self.temporal, self.temporal_data = gates
        # Research-only per-instance override; the default remains the module policy.
        self.read_intent_recovery_floor = float(READ_INTENT_RECOVERY_FLOOR)
        self.bases = torch.stack([F.normalize(site.current_basis.detach().cpu().float(), dim=-1)
                                  for site in organism.memories])

    def _replacements(self):
        layers = self.decoder.base.model.layers
        if any(isinstance(layer, SPORALayerBlend) for layer in layers):
            raise ValueError('Blended structural layers cannot be persisted')
        return {index: layer for index, layer in enumerate(layers)
                if isinstance(layer, SPORALayerReplacement)}

    def _active_checkpoint_path(self):
        return Path(
            getattr(self, 'working_checkpoint_path', WORKING_CHECKPOINT)
        )

    def _write_structural_checkpoint(self, destination, organism, state):
        destination = Path(destination)
        if getattr(self, 'persist_structural_profile', False):
            runtime = IntegratedSPORARuntime(
                self.decoder,
                organism,
                state,
                MODEL,
                checkpoint_path=destination,
            )
            runtime.save()
            return destination
        from spora.integrated_checkpoint import save_integrated

        save_integrated(
            destination,
            organism,
            state,
            self.decoder.reader,
            MODEL,
            self.decoder.layer_indices,
            replacements=self._replacements(),
            output_adapter=self.decoder.output_adapter,
        )
        return destination

    def _save_checkpoint_state(self, destination, organism, state):
        if getattr(self, 'structural_journal_path', None) is not None:
            raise ValueError(
                'Structural journal profiles require an explicit snapshot '
                'before non-finite persistence'
            )
        return self._write_structural_checkpoint(
            destination,
            organism,
            state,
        )

    def snapshot_structural_profile(self):
        journal = getattr(self, 'structural_journal_path', None)
        if journal is None:
            raise ValueError('A structural journal profile is required')
        journal = Path(journal)
        pointer = Path(
            getattr(
                self,
                'profile_pointer_path',
                self._active_checkpoint_path(),
            )
        )
        manifest = load_profile_manifest(pointer)
        generation = (
            1 if manifest is None else manifest['generation'] + 1
        )
        previous_manifest_sha256 = (
            None if manifest is None else manifest['sha256']
        )
        checkpoint = pointer.with_name(
            f'{pointer.name}.generation-{generation:08d}.pt'
        )
        new_journal = journal_path(checkpoint)
        if checkpoint.exists() or new_journal.exists():
            raise FileExistsError('Structural snapshot generation already exists')
        with lock_working_checkpoint(journal):
            current_sha = sha(journal)
            if current_sha != self._working_sha256:
                raise RevisionConflict(
                    'Structural journal changed; reload before snapshotting'
                )
            self._write_structural_checkpoint(
                checkpoint,
                self.organism,
                self.state,
            )
            checkpoint_sha = sha(checkpoint)
            ensure_journal(checkpoint, checkpoint_sha)
            published = publish_manifest(
                pointer,
                checkpoint=checkpoint,
                journal=new_journal,
                generation=generation,
                previous_manifest_sha256=previous_manifest_sha256,
            )
            self.profile_pointer_path = pointer.resolve()
            self.working_checkpoint_path = checkpoint.resolve()
            self.structural_checkpoint_sha256 = checkpoint_sha
            self.structural_journal_path = new_journal.resolve()
            self.structural_journal_events = 0
            self._working_sha256 = sha(new_journal)
            self.structural_manifest_generation = generation
            self.structural_manifest_sha256 = published['sha256']
        cleanup_deleted = []
        cleanup_error = None
        try:
            cleanup_deleted = cleanup_generations(
                pointer,
                active_generation=generation,
                keep=getattr(self, 'structural_snapshot_keep', 2),
            )
        except (OSError, ValueError) as error:
            cleanup_error = str(error)
        return {
            **structural_profile_status(self),
            'cleanup_deleted': cleanup_deleted,
            'cleanup_error': cleanup_error,
        }

    def _maybe_snapshot_journal(self, result, sequence):
        snapshot_every = int(
            getattr(self, 'structural_snapshot_every', 0)
        )
        if snapshot_every > 0 and sequence >= snapshot_every:
            try:
                result['automatic_snapshot'] = (
                    self.snapshot_structural_profile()
                )
            except (OSError, ValueError, RevisionConflict) as error:
                result['automatic_snapshot_error'] = str(error)
        return result

    def replay_structural_journal_event(self, event):
        kind = event_kind(event)
        if kind == 'finite_observation':
            if (
                self.state.cursor != event['cursor_before']
                or len(self.state.pages) != event['pages_before']
            ):
                raise ValueError(
                    'Structural journal replay does not match base state'
                )
            candidate, _ = observe_sourced(
                self.organism,
                self.state,
                event['key'],
                event['value'],
                event['source'],
                event['quality'],
                event['valid_at'],
            )
            if (
                candidate.cursor != event['cursor_after']
                or len(candidate.pages) != event['pages_after']
            ):
                raise ValueError(
                    'Structural journal replay produced another state'
                )
            self.state = candidate
            return
        if kind == 'structured_text':
            candidate, result = self._candidate_structured_text(
                event['key'],
                event['identity_text'],
                event['fact_text'],
                query_text=event['query_text'],
                minimum_write_strength=event[
                    'minimum_write_strength'
                ],
                replace_existing=event['replace_existing'],
            )
            if (
                candidate is None
                or result['revision'] != event['revision_after']
                or result['identity_length'] != event['identity_length']
                or result['fact_length'] != event['fact_length']
            ):
                raise ValueError(
                    'Structured text journal replay produced another state'
                )
            self.state = candidate
            return
        if kind == 'structured_relation':
            candidate, result = self._candidate_structured_text(
                event['entity'],
                event['identity_text'],
                event['fact_text'],
                query_text=event['query_text'],
                minimum_write_strength=event[
                    'minimum_write_strength'
                ],
                replace_existing=event['replace_existing'],
                relation=event['relation'],
                retain_previous=event['retain_previous'],
                fact_novelty=event.get('novelty_basis') == 'fact_content_v1',
            )
            if (
                candidate is None
                or result['revision'] != event['revision_after']
                or result['identity_length'] != event['identity_length']
                or result['fact_length'] != event['fact_length']
            ):
                raise ValueError(
                    'Structured relation journal replay produced another state'
                )
            self.state = candidate
            return
        if kind == 'historical_resolution':
            candidate, candidate_state = (
                self._candidate_historical_resolution(
                    event['key'],
                    event['event'],
                    value=event['value'],
                    valid_at=event['valid_at'],
                    decision=event['decision'],
                )
            )
            lookup = candidate.historical_resolutions.lookup(
                event['key'],
                event['event'],
            )
            if (
                lookup is None
                or lookup['value'] != event['value']
                or lookup['valid_at'] != event['valid_at']
                or lookup['decision'] != event['decision']
            ):
                raise ValueError(
                    'Historical journal replay produced another state'
                )
            self.organism = candidate
            self.state = candidate_state
            return
        raise ValueError('Unsupported structural journal event kind')

    def _structured_codec(self):
        structured = self.state.structured_text
        pinned = getattr(self, '_frozen_structured_codec', None)
        if pinned is not None:
            if structured is None or pinned.config_dict() != structured.codec_config:
                raise ValueError('Pinned codec no longer matches structured state')
            return pinned
        if structured is None:
            return StructuredTextMemoryCodec(
                self.base.model.embed_tokens.weight.detach().cpu(),
                memory_width=self.organism.config.memory_width,
                identity_slots=3, fact_slots=5,
                identity_slot_width=15, fact_slot_width=9,
                seed=29071, eos_token_id=self.tokenizer.eos_token_id)
        return StructuredTextMemoryCodec.from_config(
            self.base.model.embed_tokens.weight.detach().cpu(), structured.codec_config)

    def _candidate_structured_text(
        self,
        key,
        identity_text,
        fact_text,
        *,
        query_text=None,
        minimum_write_strength=0.20,
        replace_existing=False,
        relation=None,
        retain_previous=False,
        fact_novelty=False,
    ):
        if type(fact_novelty) is not bool or (fact_novelty and relation is None):
            raise ValueError('Fact novelty requires a structured relation')
        if type(key) is not int or not 0 <= key < self.organism.config.key_count:
            raise ValueError('Structured text key is outside the individual address space')
        if not isinstance(identity_text, str) or not identity_text.strip():
            raise ValueError('Identity text must be nonempty')
        if not isinstance(fact_text, str) or not fact_text.strip():
            raise ValueError('Fact text must be nonempty')
        if query_text is not None and (not isinstance(query_text, str) or not query_text.strip()):
            raise ValueError('Query text must be nonempty when supplied')
        if type(replace_existing) is not bool:
            raise ValueError('replace_existing must be a boolean')
        if type(retain_previous) is not bool:
            raise ValueError('retain_previous must be a boolean')
        if relation is not None and (
            not isinstance(relation, str)
            or not relation.strip()
            or relation != relation.strip()
            or len(relation) > 128
        ):
            raise ValueError('Structured relation label is invalid')
        from dataclasses import replace
        codec = self._structured_codec()
        identity_ids = self.tokenizer.encode(identity_text.strip(), add_special_tokens=False)
        fact_ids = self.tokenizer.encode(fact_text.strip(), add_special_tokens=False)
        if relation is not None and getattr(self, 'chunked_relations', False):
            packet, metadata = codec.encode_record(identity_ids, fact_ids)
        else:
            packet, metadata = codec.encode(identity_ids, fact_ids)
        structured = self.state.structured_text
        if structured is None:
            structured = StructuredTextMemoryState(codec.config_dict())
        elif structured.codec_config != codec.config_dict():
            raise ValueError('Structured text codec configuration changed')
        if relation is None:
            previous_slot = key if key in structured.records else None
        else:
            previous_slot = structured.relations.get((key, relation))
        previous_record = (
            None
            if previous_slot is None
            else structured.records[previous_slot]
        )
        previous = None if previous_record is None else previous_record.packet
        if previous_record is not None:
            decoded = codec.decode_record(previous_record.packet, previous_record.metadata)
            if decoded['identity']['token_ids'] != identity_ids:
                return None, {
                    'action': 'structured_text_deferred',
                    'key': key,
                    'reason': 'identity_mismatch',
                }
            if decoded['fact']['token_ids'] != fact_ids and not replace_existing:
                return None, {
                    'action': 'structured_text_deferred',
                    'key': key,
                    'reason': 'replacement_requires_explicit_intent',
                }
            if (
                relation is not None
                and decoded['fact']['token_ids'] == fact_ids
                and not replace_existing
            ):
                return None, {
                    'action': 'structured_text_deferred',
                    'key': key,
                    'relation': relation,
                    'reason': 'relation_already_exists',
                }
        observation_ids = fact_ids
        query_ids = (None if query_text is None else
                     self.tokenizer.encode(query_text.strip(), add_special_tokens=False))
        gate = StructuredTextWriteGate(
            self.base.model.embed_tokens.weight.detach().cpu(), minimum_write_strength)
        proposed = packet
        if fact_novelty:
            proposed = codec.fact_content(packet, metadata)
            if previous is not None:
                previous = codec.fact_content(previous, previous_record.metadata)
        elif packet.ndim == 2 or (previous is not None and previous.ndim == 2):
            # Compare the complete fact lanes, without counting the repeated identity.
            offset = codec.identity_slots * codec.identity_slot_width
            proposed = packet[..., offset:].flatten()
            if previous is not None:
                previous = previous[..., offset:].flatten()
        if previous is not None and proposed.numel() != previous.numel():
            width = max(proposed.numel(), previous.numel())
            proposed = F.pad(proposed, (0, width - proposed.numel()))
            previous = F.pad(previous, (0, width - previous.numel()))
        decision = gate.evaluate(proposed, previous, observation_ids, query_ids)
        if not decision['write']:
            return None, {
                'action': 'structured_text_deferred',
                'key': key,
                'gate': decision,
            }
        if relation is None:
            structured_candidate = structured.put(
                key,
                packet.detach().cpu(),
                metadata,
                self.organism.config.memory_width,
                self.organism.config.key_count,
            )
        else:
            structured_candidate = structured.put_relation(
                key,
                relation,
                packet.detach().cpu(),
                metadata,
                self.organism.config.memory_width,
                self.organism.config.key_count,
                replace_existing=replace_existing,
                retain_previous=retain_previous,
            )
        candidate = replace(
            self.state,
            structured_text=structured_candidate,
        )
        slot = (
            key
            if relation is None
            else structured_candidate.relations[(key, relation)]
        )
        return candidate, {
            'action': 'structured_text_written',
            'key': key,
            'relation': relation,
            'slot': slot,
            'gate': decision,
            'identity_length': metadata['identity_length'],
            'fact_length': metadata['fact_length'],
            'revision': candidate.structured_text.revision,
        }

    def _persist_structured_candidate(self, candidate, result, event):
        journal = getattr(self, 'structural_journal_path', None)
        if journal is not None:
            journal = Path(journal)
            with lock_working_checkpoint(journal):
                current_sha = sha(journal)
                if current_sha != self._working_sha256:
                    raise RevisionConflict(
                        'Structural journal changed; reload before writing'
                    )
                entry, new_sha = append_structural_event(
                    journal,
                    expected_digest=current_sha,
                    base_checkpoint_sha256=(
                        self.structural_checkpoint_sha256
                    ),
                    event=event,
                )
                self.state = candidate
                self._working_sha256 = new_sha
                self.structural_journal_events = entry['sequence']
            return self._maybe_snapshot_journal({
                **result,
                'journal_sequence': entry['sequence'],
                'journal_sha256': self._working_sha256,
            }, entry['sequence'])
        destination = self._active_checkpoint_path()
        with lock_working_checkpoint(destination):
            current_sha = sha(destination) if destination.exists() else None
            if current_sha != self._working_sha256:
                raise RevisionConflict(
                    'Working checkpoint changed; reload before writing'
                )
            self._save_checkpoint_state(
                destination,
                self.organism,
                candidate,
            )
            self.state = candidate
            self._working_sha256 = sha(destination)
        return result

    @torch.no_grad()
    def observe_structured_text(self, key, identity_text, fact_text, *, query_text=None,
                                minimum_write_strength=0.20, replace_existing=False):
        """Persist one explicitly segmented arbitrary-text memory record."""
        candidate, result = self._candidate_structured_text(
            key,
            identity_text,
            fact_text,
            query_text=query_text,
            minimum_write_strength=minimum_write_strength,
            replace_existing=replace_existing,
        )
        if candidate is None:
            return result
        return self._persist_structured_candidate(
            candidate,
            result,
            {
                'kind': 'structured_text',
                'key': key,
                'identity_text': identity_text,
                'fact_text': fact_text,
                'query_text': query_text,
                'minimum_write_strength': float(
                    minimum_write_strength
                ),
                'replace_existing': replace_existing,
                'revision_after': (
                    candidate.structured_text.revision
                ),
                'identity_length': result['identity_length'],
                'fact_length': result['fact_length'],
            },
        )

    @torch.no_grad()
    def observe_structured_relation(
        self,
        entity,
        relation,
        identity_text,
        fact_text,
        *,
        query_text=None,
        minimum_write_strength=0.20,
        replace_existing=False,
        retain_previous=False,
        fact_novelty=False,
    ):
        """Persist one relation of one entity without allocating a fake key."""
        candidate, result = self._candidate_structured_text(
            entity,
            identity_text,
            fact_text,
            query_text=query_text,
            minimum_write_strength=minimum_write_strength,
            replace_existing=replace_existing,
            relation=relation,
            retain_previous=retain_previous,
            fact_novelty=fact_novelty,
        )
        if candidate is None:
            return result
        return self._persist_structured_candidate(
            candidate,
            result,
            {
                'kind': 'structured_relation',
                **({'novelty_basis': 'fact_content_v1'} if fact_novelty else {}),
                'entity': entity,
                'relation': relation,
                'identity_text': identity_text,
                'fact_text': fact_text,
                'query_text': query_text,
                'minimum_write_strength': float(
                    minimum_write_strength
                ),
                'replace_existing': replace_existing,
                'retain_previous': retain_previous,
                'revision_after': (
                    candidate.structured_text.revision
                ),
                'identity_length': result['identity_length'],
                'fact_length': result['fact_length'],
            },
        )

    @torch.no_grad()
    def read_structured_relation(
        self,
        entity,
        relation,
        *,
        as_of_revision=None,
    ):
        if type(entity) is not int or entity < 0:
            raise ValueError('Structured entity must be nonnegative')
        if not isinstance(relation, str) or not relation.strip():
            raise ValueError('Structured relation must be nonempty')
        structured = self.state.structured_text
        if structured is None:
            return None
        slot = structured.relation_slot(
            entity,
            relation,
            as_of_revision=as_of_revision,
        )
        if slot is None:
            return None
        codec = self._structured_codec()
        record = structured.records[slot]
        decoded = codec.decode_record(record.packet, record.metadata)
        return {
            'entity': entity,
            'relation': relation,
            'slot': slot,
            'identity_text': self.tokenizer.decode(
                decoded['identity']['token_ids'],
                skip_special_tokens=True,
            ),
            'fact_text': self.tokenizer.decode(
                decoded['fact']['token_ids'],
                skip_special_tokens=True,
            ),
            'identity_token_ids': decoded['identity']['token_ids'],
            'fact_token_ids': decoded['fact']['token_ids'],
            'metadata': dict(record.metadata),
            'revision': record.revision,
        }

    @torch.no_grad()
    def read_structured_text(self, key):
        """Decode one persisted structured record without exposing its tensor."""
        if type(key) is not int or key < 0:
            raise ValueError('Structured text key must be a nonnegative integer')
        structured = self.state.structured_text
        if structured is None or key not in structured.records:
            return None
        codec = self._structured_codec()
        record = structured.records[key]
        decoded = codec.decode_record(record.packet, record.metadata)
        return {
            'identity_text': self.tokenizer.decode(decoded['identity']['token_ids'], skip_special_tokens=True),
            'fact_text': self.tokenizer.decode(decoded['fact']['token_ids'], skip_special_tokens=True),
            'identity_token_ids': decoded['identity']['token_ids'],
            'fact_token_ids': decoded['fact']['token_ids'],
            'metadata': dict(record.metadata),
            'revision': record.revision,
        }

    @torch.no_grad()
    def structured_memory_answer(self, question):
        """Return one exact stored fact when identity and wording agree."""
        if not isinstance(question, str) or not question.strip():
            return None
        structured = self.state.structured_text
        if structured is None or not structured.records:
            return None
        codec = self._structured_codec()
        relation_by_slot = {
            slot: pair
            for pair, slot in structured.relations.items()
        }
        historical_slots = {
            slot
            for slots in structured.history.values()
            for slot in slots
        }
        has_past = any(marker in question for marker in PAST_TIME_MARKERS)
        has_later = any(marker in question for marker in LATER_TIME_MARKERS)
        if has_past and has_later:
            return None
        matches = []
        for pair, current_slot in structured.relations.items():
            selected_slot = current_slot
            relation_temporal = 'later' if has_later else 'current'
            if has_past:
                earlier = structured.history.get(pair, ())
                if not earlier:
                    continue
                selected_slot = earlier[-1]
                relation_temporal = 'past'
            record = structured.records[selected_slot]
            decoded = codec.decode_record(record.packet, record.metadata)
            identity_text = self.tokenizer.decode(
                decoded['identity']['token_ids'],
                skip_special_tokens=True,
            ).strip()
            fact_text = self.tokenizer.decode(
                decoded['fact']['token_ids'],
                skip_special_tokens=True,
            ).strip()
            relevance = fact_relevance(
                question,
                identity_text,
                fact_text,
                relation_label=pair[1],
            )
            if relevance['matched']:
                matches.append({
                    'key': pair[0],
                    'slot': selected_slot,
                    'identity_key': pair[0],
                    'relation_label': pair[1],
                    'relation_temporal': relation_temporal,
                    'identity_text': identity_text,
                    'fact_text': fact_text,
                    'revision': record.revision,
                    **relevance,
                })
        for slot, record in structured.records.items():
            if slot in relation_by_slot or slot in historical_slots:
                continue
            decoded = codec.decode_record(record.packet, record.metadata)
            identity_text = self.tokenizer.decode(
                decoded['identity']['token_ids'],
                skip_special_tokens=True,
            ).strip()
            fact_text = self.tokenizer.decode(
                decoded['fact']['token_ids'],
                skip_special_tokens=True,
            ).strip()
            key = slot
            relation_label = None
            relevance = fact_relevance(
                question,
                identity_text,
                fact_text,
                relation_label=relation_label,
            )
            if relevance['matched']:
                matches.append({
                    'key': key,
                    'slot': slot,
                    'identity_key': key,
                    'relation_label': relation_label,
                    'relation_temporal': 'current',
                    'identity_text': identity_text,
                    'fact_text': fact_text,
                    'revision': record.revision,
                    **relevance,
                })
        if not matches:
            return None
        matches.sort(
            key=lambda row: (
                row['overlap'],
                len(row['identity_text']),
                row['revision'],
                -row['slot'],
            ),
            reverse=True,
        )
        if len(matches) > 1 and (
            matches[0]['overlap'] == matches[1]['overlap']
            and matches[0]['identity_text']
            == matches[1]['identity_text']
        ):
            return {
                'kind': 'structured_memory_answer',
                'answer': None,
                'memory_known': False,
                'reason': 'ambiguous_structured_records',
                'candidate_keys': [
                    row['key'] for row in matches[:2]
                ],
            }
        selected = matches[0]
        return {
            'kind': 'structured_memory_answer',
            'answer': selected['fact_text'],
            'fact_text': selected['fact_text'],
            'identity_text': selected['identity_text'],
            'key': selected['key'],
            'slot': selected['slot'],
            'relation_label': selected['relation_label'],
            'relation_temporal': selected['relation_temporal'],
            'revision': selected['revision'],
            'memory_known': True,
            'entity_known': True,
            'evidence': 'exact_structured_record',
            'relevance_overlap': selected['overlap'],
            'relevance_relation': selected['relation'],
        }

    @torch.no_grad()
    def structured_memory_miss(self, question):
        """Describe an explicit historical query with no verified revision."""
        if not isinstance(question, str) or not question.strip():
            return None
        structured = self.state.structured_text
        if structured is None or not structured.relations:
            return None
        has_past = any(marker in question for marker in PAST_TIME_MARKERS)
        has_later = any(marker in question for marker in LATER_TIME_MARKERS)
        if not has_past or has_later:
            return None
        relation_pairs = [
            pair
            for pair in structured.relations
            if relation_label_match(question, pair[1])
        ]
        if not relation_pairs:
            return None
        codec = self._structured_codec()
        matched = []
        for pair in relation_pairs:
            current_slot = structured.relations[pair]
            record = structured.records[current_slot]
            decoded = codec.decode_record(record.packet, record.metadata)
            identity_text = self.tokenizer.decode(
                decoded['identity']['token_ids'],
                skip_special_tokens=True,
            ).strip()
            if not identity_matches(question, identity_text):
                continue
            matched.append({
                'key': pair[0],
                'identity_text': identity_text,
                'relation_label': pair[1],
                'has_history': bool(structured.history.get(pair, ())),
            })
        if not matched:
            return {
                'kind': 'structured_memory_miss',
                'reason': 'entity_not_specified',
                'identity_text': None,
                'relation_temporal': 'past',
                'memory_known': False,
                'entity_known': False,
            }
        without_history = [
            row for row in matched if not row['has_history']
        ]
        if len(without_history) != 1 or len(matched) != 1:
            return None
        selected = without_history[0]
        return {
            'kind': 'structured_memory_miss',
            'reason': 'no_historical_revision',
            'identity_text': selected['identity_text'],
            'key': selected['key'],
            'relation_label': selected['relation_label'],
            'relation_temporal': 'past',
            'memory_known': False,
            'entity_known': True,
        }

    @torch.no_grad()
    def generate_structured_text(self, key, decoder_path, *, max_new_tokens=32):
        """Generate a fact sentence from a persisted packet via an opt-in head."""
        if type(key) is not int or key < 0:
            raise ValueError('Structured text key must be a nonnegative integer')
        structured = self.state.structured_text
        if structured is None or key not in structured.records:
            return {'accepted': False, 'reason': 'unknown_structured_memory'}
        device = next(self.base.parameters()).device
        record = structured.records[key]
        if record.packet.ndim != 1:
            return {'accepted': False, 'reason': 'single_packet_decoder_required'}
        codec = self._structured_codec()
        payload = torch.load(decoder_path, map_location='cpu', weights_only=True)
        decoder_format = payload.get('format') if isinstance(payload, dict) else None
        if decoder_format == 'spora-structured-fact-suffix-decoder-v1':
            decoder = StructuredFactSuffixDecoder.from_checkpoint(
                self.base.model.embed_tokens.weight.detach(), decoder_path,
                expected_source_sha256=sha(CHECKPOINT), expected_base_sha256=WEIGHT_SHA,
                expected_codec=codec.config_dict()).to(device).eval()
            packet = record.packet.to(device=device, dtype=torch.float32).unsqueeze(0)
            suffix_ids = decoder.generate(packet, eos_id=self.tokenizer.eos_token_id,
                                          max_new_tokens=max_new_tokens)[0].tolist()
            decoded = codec.decode(record.packet, record.metadata)
            identity_ids = decoded['identity']['token_ids']
            fact_ids = decoded['fact']['token_ids']
            # A token-subsequence check can catch observed substitutions; it is
            # not proof that the generated relation or identity is correct.
            if not contains_fact_tokens(suffix_ids, fact_ids):
                return {'accepted': False, 'reason': 'generated_fact_mismatch',
                        'revision': record.revision}
            token_ids = identity_ids + suffix_ids
        else:
            decoder = StructuredMemoryTextDecoder.from_checkpoint(
                self.base.model.embed_tokens.weight.detach(), decoder_path,
                expected_source_sha256=sha(CHECKPOINT), expected_base_sha256=WEIGHT_SHA,
                expected_format='spora-structured-memory-text-decoder-v1').to(device).eval()
            packet = record.packet.to(device=device, dtype=torch.float32).unsqueeze(0)
            token_ids = decoder.generate(packet, eos_id=self.tokenizer.eos_token_id,
                                         max_new_tokens=max_new_tokens)[0].tolist()
        return {'accepted': True, 'reason': 'structured_memory_decoder',
                'answer': self.tokenizer.decode(token_ids, skip_special_tokens=True).strip(),
                'token_ids': token_ids, 'revision': structured.records[key].revision}

    @torch.no_grad()
    def observe_sourced(self, key, value, source='direct', quality=1.0, valid_at=None):
        """Write one guarded fact and atomically publish the same individual."""
        destination = self._active_checkpoint_path()
        journal = getattr(self, 'structural_journal_path', None)
        if journal is not None:
            journal = Path(journal)
            with lock_working_checkpoint(journal):
                current_sha = sha(journal)
                if current_sha != self._working_sha256:
                    raise RevisionConflict(
                        'Structural journal changed; reload before writing'
                    )
                candidate, decision = observe_sourced(
                    self.organism,
                    self.state,
                    key,
                    value,
                    source,
                    quality,
                    valid_at,
                )
                sequence = getattr(
                    self,
                    'structural_journal_events',
                    0,
                )
                state_changed = (
                    candidate.cursor != self.state.cursor
                    or len(candidate.pages) != len(self.state.pages)
                )
                if state_changed:
                    entry, new_sha = append_structural_event(
                        journal,
                        expected_digest=current_sha,
                        base_checkpoint_sha256=(
                            self.structural_checkpoint_sha256
                        ),
                        event={
                            'kind': 'finite_observation',
                            'key': key,
                            'value': value,
                            'source': source,
                            'quality': float(quality),
                            'valid_at': valid_at,
                            'cursor_before': self.state.cursor,
                            'cursor_after': candidate.cursor,
                            'pages_before': len(self.state.pages),
                            'pages_after': len(candidate.pages),
                            'action': decision['action'],
                        },
                    )
                    sequence = entry['sequence']
                else:
                    new_sha = current_sha
                self.state = candidate
                self._working_sha256 = new_sha
                self.structural_journal_events = sequence
            result = {
                **decision,
                'journal_sequence': sequence,
                'journal_sha256': self._working_sha256,
            }
            if state_changed:
                result = self._maybe_snapshot_journal(
                    result,
                    sequence,
                )
            return result
        with lock_working_checkpoint(destination):
            current_sha = sha(destination) if destination.exists() else None
            if current_sha != self._working_sha256:
                raise RevisionConflict('Working checkpoint changed; reload before writing')
            candidate, decision = observe_sourced(self.organism, self.state, key, value,
                                                  source, quality, valid_at)
            self._save_checkpoint_state(
                destination,
                self.organism,
                candidate,
            )
            # Publish the committed state before hashing, so an I/O error cannot
            # leave this process behind a file that was already replaced.
            self.state = candidate
            self._working_sha256 = sha(destination)
        return decision

    @torch.no_grad()
    def _candidate_historical_resolution(
        self,
        key,
        event,
        *,
        value,
        valid_at,
        decision,
    ):
        from spora.historical_resolutions import HistoricalResolutions
        from spora.state_codec import flatten, restore

        schema, tensors = flatten(self.organism, self.state)
        private = {
            name: tensor.detach().clone()
            for name, tensor in tensors.items()
        }
        device = next(self.organism.parameters()).device
        with torch.random.fork_rng(devices=[]):
            candidate, candidate_state = restore(schema, private, device)
        if not hasattr(candidate, 'historical_resolutions'):
            candidate.historical_resolutions = (
                HistoricalResolutions(candidate.config.key_count).to(device)
            )
        candidate.historical_resolutions.record(
            candidate,
            candidate_state,
            key,
            event,
            value=value,
            valid_at=valid_at,
            decision=decision,
        )
        return candidate, candidate_state

    @torch.no_grad()
    def resolve_historical(self, key, event, *, value, valid_at, decision):
        """Persist an explicit adjudication via a private copy and revision lock."""
        journal = getattr(self, 'structural_journal_path', None)
        if journal is not None:
            journal = Path(journal)
            with lock_working_checkpoint(journal):
                current_sha = sha(journal)
                if current_sha != self._working_sha256:
                    raise RevisionConflict(
                        'Structural journal changed; reload before resolving'
                    )
                candidate, candidate_state = (
                    self._candidate_historical_resolution(
                        key,
                        event,
                        value=value,
                        valid_at=valid_at,
                        decision=decision,
                    )
                )
                entry, new_sha = append_structural_event(
                    journal,
                    expected_digest=current_sha,
                    base_checkpoint_sha256=(
                        self.structural_checkpoint_sha256
                    ),
                    event={
                        'kind': 'historical_resolution',
                        'key': key,
                        'event': event,
                        'value': value,
                        'valid_at': valid_at,
                        'decision': decision,
                    },
                )
                self.organism = candidate
                self.state = candidate_state
                self._working_sha256 = new_sha
                self.structural_journal_events = entry['sequence']
            result = {
                'action': 'historical_resolution_recorded',
                'key': key,
                'event': event,
                'decision': decision,
                'journal_sequence': entry['sequence'],
                'journal_sha256': self._working_sha256,
            }
            return self._maybe_snapshot_journal(
                result,
                entry['sequence'],
            )
        destination = self._active_checkpoint_path()
        with lock_working_checkpoint(destination):
            current_sha = sha(destination) if destination.exists() else None
            if current_sha != self._working_sha256:
                raise RevisionConflict('Working checkpoint changed; reload before resolving')
            candidate, candidate_state = (
                self._candidate_historical_resolution(
                    key,
                    event,
                    value=value,
                    valid_at=valid_at,
                    decision=decision,
                )
            )
            self._save_checkpoint_state(
                destination,
                candidate,
                candidate_state,
            )
            # Publish immediately after the atomic save, before hashing.
            self.organism, self.state = candidate, candidate_state
            self._working_sha256 = sha(destination)
        return {'action': 'historical_resolution_recorded', 'key': key, 'event': event, 'decision': decision}

    def _candidate_decision(self, candidate, *, calibrated_gate=None, policy_id=None):
        """Evaluate the same candidate rules for preview and persistence."""
        if not isinstance(candidate, ObservationCandidate):
            raise TypeError('An ObservationCandidate is required')
        if (calibrated_gate is None) != (policy_id is None):
            raise ValueError('Calibrated gate and policy id must be supplied together')
        if calibrated_gate is None:
            decision = write_guard(candidate, key_count=self.organism.config.key_count,
                                   value_count=self.organism.config.value_count,
                                   current_cursor=self.state.cursor)
        else:
            decision = calibrated_write_guard(
                candidate, calibrated_gate, key_count=self.organism.config.key_count,
                value_count=self.organism.config.value_count, current_cursor=self.state.cursor,
                policy_id=policy_id)
        # This runtime's output adapter has exactly the beverage vocabulary in
        # WORDS. Never silently coerce a parsed surface value to another symbol.
        if candidate.value_index is not None and (
                candidate.value_index >= len(WORDS)
                or candidate.value_text != WORDS[candidate.value_index]):
            decision['reasons'].append('finite_value_text_mismatch')
            decision['write'] = False
        return decision

    @torch.no_grad()
    def observe_candidate(self, candidate, *, calibrated_gate=None, policy_id=None):
        """Persist only a fully resolved candidate; rejected candidates are side-effect free."""
        decision = self._candidate_decision(candidate, calibrated_gate=calibrated_gate, policy_id=policy_id)
        if not decision['write']:
            return {'action': 'defer', 'reason': 'candidate_guard', 'reasons': decision['reasons']}
        return self.observe_sourced(candidate.subject_key, candidate.value_index,
                                    candidate.source, candidate.quality, candidate.valid_at)

    @torch.no_grad()
    def observe_text(self, text, *, policy_id='spora-polarity-calibration-20261111-v1',
                     source='unknown', quality=1.0, preview=False):
        """Parse and transactionally observe one Chinese statement.

        This is opt-in because the parser and heads are still research
        artifacts. Source must be supplied by the caller; parsing text does not
        establish whether its contents are firsthand or reported.
        """
        if self.natural_write_heads is None:
            raise ValueError('Natural write heads are not enabled for this runtime')
        if not isinstance(text, str) or not text.strip():
            raise ValueError('A nonempty observation text is required')
        if type(preview) is not bool:
            raise ValueError('preview must be a boolean')
        from dataclasses import asdict, replace
        from scripts.deepseek_spora_natural_observation_transaction_pilot import (
            build_components, parse_candidate)
        parsed = parse_candidate(self, text, build_components(self))
        candidate = replace(parsed.pop('candidate'), source=source, quality=quality)
        gate = parsed.pop('gate')
        if preview:
            decision = self._candidate_decision(candidate, calibrated_gate=gate, policy_id=policy_id)
            decision['write'] = False
            decision['reasons'].append('natural_subject_attribution_unverified')
            return {**parsed, 'action': 'preview', 'candidate': asdict(candidate),
                    'decision': decision}
        decision = self._candidate_decision(candidate, calibrated_gate=gate, policy_id=policy_id)
        decision['write'] = False
        decision['reasons'].append('natural_subject_attribution_unverified')
        return {**parsed, 'action': 'defer',
                'result': {'action': 'defer', 'reason': 'candidate_guard', 'reasons': decision['reasons']}}

    def _bounded_free_history(self):
        selected = []
        used = 0
        for message in reversed(self.free_history):
            content = message.get('content', '')
            if used + len(content) > MAX_FREE_HISTORY_CHARS:
                break
            selected.append(message)
            used += len(content)
        return list(reversed(selected))

    def _free_messages(
        self,
        question,
        include_system=True,
        provenance_mode='off',
        structural_evidence=None,
        structural_history_mode='full',
        structural_evidence_position='before_question',
        structural_miss=None,
    ):
        if structural_history_mode not in {'full', 'user_only', 'none'}:
            raise ValueError('structural_history_mode is invalid')
        if structural_evidence_position not in {
            'before_question',
            'after_question',
            'system',
        }:
            raise ValueError('structural_evidence_position is invalid')
        if structural_evidence is not None and structural_miss is not None:
            raise ValueError(
                'Structural evidence and miss cannot be combined'
            )
        system_parts = [FREE_SYSTEM_PROMPT] if FREE_SYSTEM_PROMPT else []
        self.last_value_reflection = ''
        self.last_value_reflection_packet = None
        if self.value_store is not None:
            include_recent = is_self_expression_question(question)
            if hasattr(self.value_store, 'reflection_packet'):
                packet = self.value_store.reflection_packet(
                    question,
                    include_recent=include_recent,
                    evidence_policy=getattr(
                        self,
                        'reflection_evidence_policy',
                        'feedback_only',
                    ),
                )
                reflection = packet['context']
            else:
                reflection = (
                    self.value_store.reflection_context(
                        question,
                        include_recent=True,
                    )
                    if include_recent
                    else self.value_store.reflection_context(question)
                )
                packet = {
                    'format': 'spora-value-reflection-packet-v1',
                    'query': question,
                    'include_recent': include_recent,
                    'records': [],
                    'context': reflection,
                }
            self.last_value_reflection = reflection
            self.last_value_reflection_packet = packet
            if reflection:
                system_parts.append(reflection)
        self.last_structural_evidence = structural_evidence
        structural_text = ''
        if structural_evidence is not None:
            answer = structural_evidence.get('answer')
            identity = structural_evidence.get('identity_text')
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError('Structural evidence answer is invalid')
            temporal = structural_evidence.get('relation_temporal')
            temporal_label = {
                'past': '过去',
                'current': '当前',
                'later': '后来',
            }.get(temporal, '未标注')
            revision = structural_evidence.get('revision')
            revision_text = (
                f'，版本：{revision}'
                if type(revision) is int and revision >= 0
                else ''
            )
            structural_text = (
                '可用结构化记忆事实'
                f'（时间范围：{temporal_label}{revision_text}）：'
                f'{identity if isinstance(identity, str) else "记录"}：'
                f'{answer.strip()}。'
                '这是可检查的事实证据，'
                '只表示其标注时间范围内的内容，'
                '不是角色设定、身份或行为规则。'
            )
            if structural_evidence.get('kind') == 'structured_revision_pair':
                records = structural_evidence['records']
                total = structural_evidence['version_count']
                structural_text = f'{identity}的记录（共{total}版）：' + '；'.join(
                    f'第{r["local_version"]}版（{"当前" if r["local_version"] == total else "历史"}）：{r["fact_text"]}'
                    for r in records
                ) + '。'
            elif structural_evidence.get('revision_context') == 'compact':
                local = structural_evidence['local_version']
                structural_text = f'{identity}的第{local}版记录（{temporal_label}）：{answer.strip()}。'
        structural_miss_text = ''
        if structural_miss is not None:
            reason = structural_miss.get('reason')
            identity = structural_miss.get('identity_text')
            if reason == 'no_unique_record':
                structural_miss_text = f'关于{identity}，现有记录中没有能唯一对应这一问题的事实。'
            elif reason == 'no_historical_revision':
                structural_miss_text = (
                    '结构化记忆检索结果（时间范围：过去）：'
                    f'{identity if isinstance(identity, str) else "该实体"}'
                    '没有可验证的历史 revision。'
                    '这是检索结果，不是角色设定或回答规则。'
                )
            elif reason == 'entity_not_specified':
                structural_miss_text = (
                    '结构化记忆检索结果（时间范围：过去）：'
                    '当前问题没有指定可识别的实体，'
                    '因此没有可验证的对应历史记录。'
                    '这是检索结果，不是角色设定或回答规则。'
                )
            else:
                raise ValueError('Structural miss reason is invalid')
        structural_context = structural_text or structural_miss_text
        if structural_context and structural_evidence_position == 'system':
            if not include_system:
                raise ValueError(
                    'System structural evidence requires include_system'
                )
            system_parts.append(structural_context)
        system = '\n\n'.join(system_parts)
        history = self._bounded_free_history()
        if structural_evidence is not None or structural_miss is not None:
            if structural_history_mode == 'user_only':
                history = [
                    message
                    for message in history
                    if message.get('role') == 'user'
                ]
            elif structural_history_mode == 'none':
                history = []
        messages = [
            *history,
            {'role': 'user', 'content': question},
        ]
        if structural_context:
            if structural_evidence_position == 'before_question':
                messages[-1]['content'] = (
                    structural_context
                    + '\n\n用户问题：'
                    + question
                )
            elif structural_evidence_position == 'after_question':
                messages[-1]['content'] = (
                    question
                    + '\n\n结构化记忆上下文：\n'
                    + structural_context
                )
        memory_mode = provenance_mode in {
            'memory',
            'memory_focus',
            'memory_soft',
            'memory_seed',
            'memory_copy',
            'formation',
        }
        fact_limit = (
            1
            if provenance_mode in {
                'memory_focus',
                'memory_soft',
                'memory_seed',
                'memory_copy',
            }
            else 2
        )
        if provenance_mode == 'off':
            facts = []
        elif provenance_mode == 'formation':
            facts = list(formation_facts())
        else:
            facts = select_provenance_facts(question, fact_limit)
        provenance_evidence = []
        if memory_mode and facts:
            if self.provenance_memory is None:
                self.provenance_memory = ProvenanceMemory.from_model(
                    self.base,
                    self.tokenizer,
                )
            memory_rows = (
                self.provenance_memory.retrieve_ids(
                    fact['id']
                    for fact in facts
                )
                if provenance_mode == 'formation'
                else self.provenance_memory.retrieve(
                    question,
                    fact_limit,
                )
            )
            facts = [
                {'id': row['id']}
                for row in memory_rows
            ]
            provenance_text = '\n'.join([
                '从结构化来源记忆读取到的事实：',
                *[f'- {row["text"]}' for row in memory_rows],
                '这些是来源事实，不是角色设定或行为规则。',
            ])
            provenance_evidence = [
                row['text']
                for row in memory_rows
            ]
        else:
            provenance_text = render_provenance_facts(facts)
            provenance_evidence = [
                fact['text']
                for fact in facts
            ]
        self.last_provenance_facts = [fact['id'] for fact in facts]
        self.last_provenance_evidence = provenance_evidence
        self.last_provenance_copy_ids = (
            self.provenance_memory.copy_token_ids(question, 1)
            if provenance_mode == 'memory_copy' and facts
            else []
        )
        self.last_provenance_seed_ids = (
            self.provenance_memory.copy_content_token_ids(question, 1)
            if provenance_mode == 'memory_seed' and facts
            else []
        )
        if include_system and system:
            messages.insert(0, {'role': 'system', 'content': system})
        if provenance_text:
            if provenance_mode in {
                'system',
                'memory',
                'memory_focus',
                'formation',
            } and include_system:
                if messages[0]['role'] == 'system':
                    messages[0]['content'] += '\n\n' + provenance_text
                else:
                    messages.insert(
                        0,
                        {'role': 'system', 'content': provenance_text},
                    )
            else:
                messages[-1]['content'] = (
                    provenance_text
                    + '\n\n用户问题：'
                    + question
                )
        return messages

    def _effective_provenance_mode(self, question, requested):
        if requested in {'auto', 'auto_seed'}:
            if not is_provenance_question(question):
                return 'formation'
            return (
                'memory_seed'
                if provenance_response_intent(question) == 'expand'
                else 'memory_copy'
            )
        return requested

    def _observe_value_feedback(self, question):
        if self.value_store is None or self.last_value_experience_id is None:
            return None
        candidates = getattr(self, 'last_candidates', [])
        candidate_experience = getattr(
            self,
            'last_candidate_experience_id',
            None,
        )
        if candidates and candidate_experience is not None:
            selected_index = parse_candidate_selection(
                question,
                len(candidates),
            )
            if selected_index is not None:
                return self.value_store.record_candidate_choice(
                    candidate_experience,
                    candidates,
                    selected_index,
                    rationale=question.strip(),
                )
        return self.value_store.record_feedback(
            self.last_value_experience_id,
            question,
        )

    def choose_candidate(self, index, *, rationale=None):
        if self.value_store is None:
            raise ValueError('Value experience store is unavailable')
        candidates = getattr(self, 'last_candidates', [])
        experience_id = getattr(
            self,
            'last_candidate_experience_id',
            None,
        )
        if (
            not candidates
            or experience_id is None
            or type(index) is not int
            or not 0 <= index < len(candidates)
        ):
            raise ValueError('No candidate inventory is available')
        return self.value_store.record_candidate_choice(
            experience_id,
            candidates,
            index,
            rationale=rationale,
        )

    def record_last_outcome(
        self,
        outcome,
        *,
        text=None,
        source=None,
        score=None,
    ):
        if self.value_store is None:
            raise ValueError('Value experience store is unavailable')
        experience_id = getattr(
            self,
            'last_value_experience_id',
            None,
        )
        if experience_id is None:
            raise ValueError('No previous value experience is available')
        return self.value_store.record_outcome(
            experience_id,
            outcome,
            text=text,
            source=source,
            score=score,
        )

    def structural_memory_answer(self, question, *, max_new_tokens=32):
        if (
            not isinstance(question, str)
            or not question.strip()
            or self.decoder is None
            or self.state is None
            or not hasattr(self, 'structural_selector')
        ):
            raise ValueError('Structural memory query is unavailable')
        structured = self.structured_memory_answer(question)
        if structured is not None:
            return structured
        numeric_entity = re.search(
            r'(?:对象|编号)\s*(\d+)|(\d+)\s*号',
            question,
        )
        known_names = getattr(self, 'structural_known_names', ())
        entity_known = bool(numeric_entity) or known_entity_in_question(
            question,
            known_names,
        )
        if known_names and not entity_known:
            return {
                'kind': 'structural_memory_answer',
                'answer': None,
                'predicted_key': None,
                'memory_mode': None,
                'event_time': None,
                'memory_value_index': None,
                'memory_value': 'unknown',
                'memory_known': False,
                'entity_known': False,
                'memory_output_gain': getattr(
                    self,
                    'structural_memory_gain',
                    16.0,
                ),
                'limitations': [
                    'Unknown entities do not invoke the address selector.',
                    'Finite known names only.',
                ],
            }
        from scripts.deepseek_pooled_address import extract
        features, masks = extract(
            self.base,
            self.tokenizer,
            [question.strip()],
            batch_size=1,
        )
        with torch.inference_mode():
            addresses = self.structural_selector(
                features.to(next(self.base.parameters()).device),
                masks.to(next(self.base.parameters()).device),
            )
        bases = self.structural_bases
        predicted_key = int(
            (addresses[0][0] @ bases[0].T).argmax(-1)
        )
        temporal_intent = constrain_temporal_intent(
            question.strip(),
            0,
        )
        if temporal_intent == 3:
            raise ValueError('Temporal memory intent is ambiguous')
        mode = ('current', 'past', 'later')[temporal_intent]
        selection = _select_effective_memory_event(
            self.organism,
            self.state,
            predicted_key,
            mode,
        )
        if selection is not None and selection['status'] != 'experimental_candidate':
            return {
                'kind': 'structural_memory_answer',
                'answer': None,
                'predicted_key': predicted_key,
                'memory_mode': mode,
                'event_time': None,
                'memory_value_index': None,
                'memory_value': 'unknown',
                'memory_known': False,
                'entity_known': True,
                'event_selection': selection,
                'limitations': [
                    'Temporal event selection can abstain on incomplete or uncertain history.',
                    'Event selection is experimental and cannot certify memory completeness.',
                ],
            }
        event_time = None if selection is None else selection['event_time']
        args, memory_logits = _prepare_memory_read(
            self.organism,
            self.state,
            predicted_key,
            mode,
            event_time,
        )
        # History pages require the event-bound address from _prepare_memory_read.
        if mode == 'current':
            args['memory_addresses'] = tuple(address[:1] for address in addresses)
        value_index = int(memory_logits.argmax(-1)[0])
        memory_known = 0 <= value_index < len(WORDS)
        if not memory_known:
            return {
                'kind': 'structural_memory_answer',
                'answer': None,
                'predicted_key': predicted_key,
                'memory_mode': mode,
                'event_time': event_time,
                'memory_value_index': value_index,
                'memory_value': 'unknown',
                'memory_known': False,
                'entity_known': True,
                'event_selection': selection,
                'memory_output_gain': getattr(
                    self,
                    'structural_memory_gain',
                    16.0,
                ),
                'limitations': [
                    'Temporal mode uses explicit question markers.',
                    'Selector is supervised on finite numbered questions.',
                    'Unknown values do not invoke language generation.',
                    'Open-world and renamed-entity memory are not covered.',
                ],
            }
        messages = self._free_messages(
            question.strip(),
            include_system=True,
            provenance_mode='formation',
        )
        text = render_chat_text(self.tokenizer, messages)
        if '<think>' in text and '</think>' not in text:
            text += '</think>\n\n'
        inputs = self.tokenizer(
            text,
            return_tensors='pt',
            add_special_tokens=False,
        ).to(next(self.base.parameters()).device)
        target_ids = self.tokenizer(
            WORDS[value_index],
            add_special_tokens=False,
            return_tensors='pt',
        ).input_ids[0]
        if target_ids.numel() < 1:
            raise ValueError('Known memory value has an empty token span')
        output = self.decoder.generate(
            **inputs,
            **args,
            memory_output_logits=memory_logits,
            memory_output_gain=getattr(
                self,
                'structural_memory_gain',
                16.0,
            ),
            memory_output_tokens=target_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=(
                self.tokenizer.pad_token_id
                or self.tokenizer.eos_token_id
            ),
            eos_token_id=self.tokenizer.eos_token_id,
        )
        answer = self.tokenizer.decode(
            output[0, inputs['input_ids'].shape[1]:],
            skip_special_tokens=True,
        ).strip()
        return {
            'kind': 'structural_memory_answer',
            'answer': answer,
            'predicted_key': predicted_key,
            'memory_mode': mode,
            'event_time': event_time,
            'event_selection': selection,
            'memory_value_index': value_index,
            'memory_value': (
                WORDS[value_index]
                if memory_known
                else 'unknown'
            ),
            'memory_known': memory_known,
            'entity_known': True,
            'memory_output_gain': getattr(
                self,
                'structural_memory_gain',
                16.0,
            ),
            'limitations': [
                'Temporal mode uses explicit question markers.',
                'Selector is supervised on finite numbered questions.',
                'Open-world and renamed-entity memory are not covered.',
                'Event selection is experimental and cannot certify memory completeness.',
            ],
        }

    def _record_value_experience(self, question, answer, receipt=None):
        if self.value_store is None:
            return None
        fact_ids = list(getattr(
            self,
            'last_provenance_facts',
            [],
        ))
        evidence = list(getattr(
            self,
            'last_provenance_evidence',
            [],
        ))
        usage = None
        if evidence:
            usage = provenance_usage(answer, evidence)
            if len(fact_ids) != len(usage['per_evidence']):
                raise ValueError(
                    'Provenance facts and evidence scores do not align'
                )
            usage['per_evidence'] = [
                {
                    'fact_id': fact_id,
                    **score,
                }
                for fact_id, score in zip(
                    fact_ids,
                    usage['per_evidence'],
                    strict=True,
                )
            ]
        self.last_value_experience_id = self.value_store.record_experience(
            question,
            answer,
            provenance_route=getattr(
                self,
                'last_provenance_route',
                'off',
            ),
            provenance_facts=getattr(
                self,
                'last_provenance_facts',
                [],
            ),
            provenance_usage=usage,
            self_state=is_self_expression_question(question),
            **({'generation_event_hash': receipt['event_hash']} if receipt else {}),
        )
        return self.last_value_experience_id

    @torch.no_grad()
    def free_answer(
        self,
        question,
        *,
        max_new_tokens=192,
        think_mode='closed',
        repetition_penalty=1.0,
        no_repeat_ngram_size=0,
        do_sample=False,
        temperature=0.6,
        top_p=0.95,
        top_k=0,
        num_beams=1,
        include_system=True,
        provenance_mode='off',
        evidence_copy_target_mass=0.35,
        evidence_copy_strength=8.0,
        candidate_count=1,
        candidate_negative_weight=1.25,
        record_experience=True,
        structural_memory=False,
        structural_evidence=None,
        structural_history_mode='full',
        structural_evidence_position='before_question',
        structural_miss=None,
        structural_evidence_copy=False,
        structural_evidence_copy_target_mass=0.35,
        structural_evidence_copy_strength=8.0,
    ):
        if not isinstance(question, str) or not question.strip():
            raise ValueError('A nonempty question is required')
        if getattr(self, 'require_generation_witness', False):
            if not getattr(self, 'generation_trace_path', None):
                raise ValueError('Generation witness is required')
            if getattr(self, 'generation_witness', None) is None:
                raise ValueError('Generation witness authority is required')
        if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 512:
            raise ValueError('max_new_tokens must be between 1 and 512')
        if think_mode not in {'raw', 'closed'}:
            raise ValueError('think_mode must be raw or closed')
        if (
            not isinstance(repetition_penalty, (int, float))
            or not 1.0 <= repetition_penalty <= 2.0
        ):
            raise ValueError('repetition_penalty must be between 1 and 2')
        if (
            type(no_repeat_ngram_size) is not int
            or not 0 <= no_repeat_ngram_size <= 8
        ):
            raise ValueError('no_repeat_ngram_size must be between 0 and 8')
        if type(do_sample) is not bool:
            raise ValueError('do_sample must be a boolean')
        if (
            not isinstance(temperature, (int, float))
            or not 0 < temperature <= 2
        ):
            raise ValueError('temperature must be between 0 and 2')
        if (
            not isinstance(top_p, (int, float))
            or not 0 < top_p <= 1
        ):
            raise ValueError('top_p must be between 0 and 1')
        if type(top_k) is not int or top_k < 0:
            raise ValueError('top_k must be a nonnegative integer')
        if type(num_beams) is not int or num_beams < 1:
            raise ValueError('num_beams must be a positive integer')
        if type(candidate_count) is not int or not 1 <= candidate_count <= 8:
            raise ValueError('candidate_count must be between 1 and 8')
        if candidate_count > 1 and num_beams > 1:
            raise ValueError('Candidate sampling cannot use beam search')
        if (
            isinstance(candidate_negative_weight, bool)
            or not isinstance(candidate_negative_weight, (int, float))
            or not 0 <= candidate_negative_weight <= 4
        ):
            raise ValueError('candidate_negative_weight is invalid')
        if type(include_system) is not bool:
            raise ValueError('include_system must be a boolean')
        if type(record_experience) is not bool:
            raise ValueError('record_experience must be a boolean')
        if type(structural_memory) is not bool:
            raise ValueError('structural_memory must be a boolean')
        if structural_evidence is not None and (
            not isinstance(structural_evidence, dict)
            or not isinstance(structural_evidence.get('answer'), str)
            or not structural_evidence['answer'].strip()
        ):
            raise ValueError('structural_evidence is invalid')
        if structural_history_mode not in {'full', 'user_only', 'none'}:
            raise ValueError('structural_history_mode is invalid')
        if structural_evidence_position not in {
            'before_question',
            'after_question',
            'system',
        }:
            raise ValueError('structural_evidence_position is invalid')
        if structural_evidence is not None and structural_miss is not None:
            raise ValueError(
                'Structural evidence and miss cannot be combined'
            )
        if structural_evidence_position == 'system' and not include_system:
            raise ValueError(
                'System structural evidence requires include_system'
            )
        if type(structural_evidence_copy) is not bool:
            raise ValueError('structural_evidence_copy must be a boolean')
        if (
            not isinstance(structural_evidence_copy_target_mass, (int, float))
            or isinstance(structural_evidence_copy_target_mass, bool)
            or not 0 < structural_evidence_copy_target_mass <= 1
            or not isinstance(structural_evidence_copy_strength, (int, float))
            or isinstance(structural_evidence_copy_strength, bool)
            or not math.isfinite(structural_evidence_copy_strength)
            or structural_evidence_copy_strength <= 0
        ):
            raise ValueError('Structural evidence copy settings are invalid')
        if structural_evidence_copy and structural_evidence is None:
            raise ValueError(
                'Structural evidence copy requires structural evidence'
            )
        if structural_memory and (
            self.decoder is None
            or self.state is None
            or not hasattr(self.decoder, '_memory_context')
        ):
            raise ValueError('Structural memory path is unavailable')
        if structural_memory and (
            self.free_output_adapter is not None
            or self.free_layer_adapters
            or self.free_projection_adapters
        ):
            raise ValueError('Free adapters cannot be combined with structural memory')
        if provenance_mode not in PROVENANCE_MODES:
            raise ValueError('provenance_mode is invalid')
        if (
            not isinstance(evidence_copy_target_mass, (int, float))
            or not 0 < evidence_copy_target_mass <= 1
            or isinstance(evidence_copy_strength, bool)
            or not isinstance(evidence_copy_strength, (int, float))
            or not math.isfinite(evidence_copy_strength)
            or evidence_copy_strength <= 0
        ):
            raise ValueError('Evidence copy settings are invalid')
        effective_provenance_mode = self._effective_provenance_mode(
            question,
            provenance_mode,
        )
        self.last_provenance_route = effective_provenance_mode
        if record_experience:
            self._observe_value_feedback(question)
        messages = self._free_messages(
            question,
            include_system,
            effective_provenance_mode,
            structural_evidence=structural_evidence,
            structural_history_mode=structural_history_mode,
            structural_evidence_position=structural_evidence_position,
            structural_miss=structural_miss,
        )
        text = render_chat_text(self.tokenizer, messages)
        trace_path = getattr(self, 'generation_trace_path', None)
        # Forced memory tokens are answer content, never native reasoning.
        if trace_path and effective_provenance_mode in {'memory_seed', 'memory_copy'}:
            think_mode = 'closed'
        if trace_path and not text.rstrip().endswith('<think>'):
            raise ValueError('Expected a native DeepSeek generation prompt')
        if think_mode == 'closed' and (trace_path or ('<think>' in text and '</think>' not in text)):
            text += '</think>\n\n'
        device = next(self.base.parameters()).device
        inputs = self.tokenizer(
            text,
            return_tensors='pt',
            add_special_tokens=False,
        )
        if hasattr(inputs, 'to'):
            inputs = inputs.to(device)
        else:
            inputs = {
                name: value.to(device)
                for name, value in inputs.items()
            }
        options = {
            'max_new_tokens': max_new_tokens,
            'do_sample': do_sample,
            'num_beams': num_beams,
            'pad_token_id': (
                self.tokenizer.pad_token_id
                or self.tokenizer.eos_token_id
            ),
            'eos_token_id': self.tokenizer.eos_token_id,
            'repetition_penalty': repetition_penalty,
        }
        if no_repeat_ngram_size:
            options['no_repeat_ngram_size'] = no_repeat_ngram_size
        if do_sample:
            options.update({
                'temperature': float(temperature),
                'top_p': float(top_p),
                'top_k': top_k,
            })
        if num_beams > 1:
            options['early_stopping'] = True
        if candidate_count > 1:
            if effective_provenance_mode not in {'off', 'formation'}:
                raise ValueError(
                    'Candidate sampling is limited to ungrounded formation turns'
                )
            options.update({
                'do_sample': True,
                'num_return_sequences': candidate_count,
                'temperature': float(temperature),
                'top_p': float(top_p),
                'top_k': top_k,
            })
        if effective_provenance_mode == 'memory_copy':
            copy_ids = list(self.last_provenance_copy_ids)
            if not copy_ids:
                raise ValueError('No provenance fact is available to copy')
            if len(copy_ids) > 512:
                raise ValueError('Provenance fact exceeds the copy budget')
            options['max_new_tokens'] = max(
                options['max_new_tokens'],
                len(copy_ids),
            )
            output_embeddings = self.base.get_output_embeddings()
            if output_embeddings is None:
                raise ValueError('Output embedding is unavailable')
            vocab_size = output_embeddings.weight.shape[0]
            if max(copy_ids) >= vocab_size:
                raise ValueError('Provenance token is outside the model vocabulary')
            slot_bias = torch.zeros(
                (len(copy_ids), vocab_size),
                dtype=torch.float32,
            )
            slot_bias[
                torch.arange(len(copy_ids)),
                torch.tensor(copy_ids, dtype=torch.long),
            ] = 10000
            options['logits_processor'] = [
                MemorySequenceLogitsProcessor(
                    slot_bias,
                    inputs['input_ids'].shape[1],
                )
            ]
        if effective_provenance_mode == 'memory_seed':
            seed_ids = list(self.last_provenance_seed_ids)
            if not seed_ids:
                raise ValueError('No provenance fact is available to seed')
            if len(seed_ids) > 512:
                raise ValueError('Provenance seed exceeds the copy budget')
            output_embeddings = self.base.get_output_embeddings()
            if output_embeddings is None:
                raise ValueError('Output embedding is unavailable')
            vocab_size = output_embeddings.weight.shape[0]
            if max(seed_ids) >= vocab_size:
                raise ValueError('Provenance token is outside the model vocabulary')
            slot_bias = torch.zeros(
                (len(seed_ids), vocab_size),
                dtype=torch.float32,
            )
            slot_bias[
                torch.arange(len(seed_ids)),
                torch.tensor(seed_ids, dtype=torch.long),
            ] = 10000
            options['max_new_tokens'] += len(seed_ids)
            options['logits_processor'] = [
                MemorySequenceLogitsProcessor(
                    slot_bias,
                    inputs['input_ids'].shape[1],
                )
            ]
        evidence_copy_processor = None
        if (
            effective_provenance_mode == 'memory_soft'
            and self.last_provenance_evidence
        ):
            output_embeddings = self.base.get_output_embeddings()
            if output_embeddings is None:
                raise ValueError('Output embedding is unavailable')
            evidence_ids = self.tokenizer.encode(
                '\n'.join(self.last_provenance_evidence),
                add_special_tokens=False,
            )
            evidence_copy_processor = EvidenceCopyLogitsProcessor(
                evidence_ids,
                output_embeddings.weight.shape[0],
                target_mass=evidence_copy_target_mass,
                strength=evidence_copy_strength,
            )
            options['logits_processor'] = [evidence_copy_processor]
        structural_evidence_copy_processor = None
        if structural_evidence_copy:
            output_embeddings = self.base.get_output_embeddings()
            if output_embeddings is None:
                raise ValueError('Output embedding is unavailable')
            identity = structural_evidence.get('identity_text')
            evidence_text = (
                f'{identity}{structural_evidence["answer"]}'
                if isinstance(identity, str) and identity.strip()
                else structural_evidence['answer']
            )
            evidence_ids = self.tokenizer.encode(
                evidence_text,
                add_special_tokens=False,
            )
            structural_evidence_copy_processor = (
                EvidenceCopyLogitsProcessor(
                    evidence_ids,
                    output_embeddings.weight.shape[0],
                    target_mass=structural_evidence_copy_target_mass,
                    strength=structural_evidence_copy_strength,
                )
            )
            options.setdefault('logits_processor', []).append(
                structural_evidence_copy_processor
            )
        trace = None
        if trace_path:
            trace = GenerationTrace(
                trace_path, self.tokenizer, inputs['input_ids'][0].tolist(),
                native=think_mode == 'raw', count=candidate_count, streamed=num_beams == 1,
                witness=getattr(self, 'generation_witness', None),
                context={
                    'base_sha256': WEIGHT_SHA, 'route': effective_provenance_mode,
                    'runtime_binding_sha256': getattr(self, 'generation_runtime_binding_sha256', None),
                    'witness_fingerprint': getattr(self, 'generation_witness_fingerprint', None),
                    'question_sha256': digest(question.encode('utf-8')),
                    'record_experience': record_experience,
                    'facts': list(self.last_provenance_facts),
                    'forced_prefix': list(self.last_provenance_copy_ids or self.last_provenance_seed_ids),
                    'reflection_sources': [r['experience_id'] for r in
                                           (self.last_value_reflection_packet or {}).get('records', [])],
                    'structural_memory': structural_memory, 'structural_evidence': structural_evidence,
                    'structural_miss': structural_miss,
                    'processors': [type(p).__name__ for p in options.get('logits_processor', [])],
                    'options': {k: v for k, v in options.items() if k != 'logits_processor'},
                    'adapter': self.free_output_adapter is not None,
                    'layers': sorted(self.free_layer_adapters),
                    'projections': sorted(self.free_projection_adapters),
                },
            )
            if trace.streamed:
                options['streamer'] = trace
        original_head = getattr(self.base, 'lm_head', None)
        adapter = getattr(self, 'free_output_adapter', None)
        original_layers = {}
        original_projections = {}
        for index, layer_adapter in self.free_layer_adapters.items():
            original_layers[index] = self.base.model.layers[index]
            self.base.model.layers[index] = layer_adapter
        for path, projection_adapter in self.free_projection_adapters.items():
            parent, name = resolve_module(self.base, path)
            original_projections[path] = (parent, name, getattr(parent, name))
            setattr(parent, name, projection_adapter)
        if adapter is not None and original_head is not None:
            self.base.lm_head = adapter
        try:
            if structural_memory:
                output = self.decoder.generate(
                    **inputs,
                    memory_state=self.state,
                    current_only=True,
                    **options,
                )
            else:
                output = self.base.generate(
                    **inputs,
                    **options,
                )
        except BaseException as error:
            if trace is not None:
                try:
                    trace.abandon(f'generation_exception:{type(error).__name__}')
                except Exception:
                    pass
            raise
        finally:
            if original_head is not None:
                self.base.lm_head = original_head
            for index, layer in original_layers.items():
                self.base.model.layers[index] = layer
            for parent, name, module in original_projections.values():
                setattr(parent, name, module)
        tails = output[:, inputs['input_ids'].shape[1]:]
        observed = trace.finish(output.tolist()) if trace else None
        answers = [item['answer'] for item in observed] if trace else [
            self.tokenizer.decode(
                tail,
                skip_special_tokens=True,
            ).strip()
            for tail in tails
        ]
        candidate_scores = []
        candidate_index = 0
        if candidate_count > 1:
            candidate_scores = (
                [{
                    'positive_similarity': 0.0,
                    'negative_similarity': 0.0,
                    'score': 0.0,
                } for _ in answers]
                if self.value_store is None
                else self.value_store.preference_scores(
                    answers,
                    negative_weight=candidate_negative_weight,
                )
            )
            eligible = [i for i, item in enumerate(observed or []) if item['ended'] and answers[i]]
            candidate_index = max(
                eligible or range(len(answers)),
                key=lambda index: candidate_scores[index]['score'],
            )
        receipt = trace.commit(candidate_index) if trace else None
        answer = answers[candidate_index]
        complete = not trace or (bool(answer) and observed[candidate_index]['ended'])
        if not complete:
            record_experience = False
            self.last_value_experience_id = None
        can_choose = candidate_count > 1 and (
            not trace or all(item['ended'] and item['answer'] for item in observed)
        )
        self.last_candidates = (
            answers
            if can_choose
            else []
        )
        self.last_candidate_index = (
            candidate_index
            if can_choose
            else None
        )
        if complete:
            self.free_history.extend([
                {'role': 'user', 'content': question},
                {'role': 'assistant', 'content': answer},
            ])
            self.free_history = self._bounded_free_history()
        experience_id = (
            self._record_value_experience(question, answer, receipt)
            if record_experience
            else None
        )
        self.last_candidate_experience_id = (
            experience_id
            if record_experience and can_choose
            else None
        )
        return {
            'kind': 'free_chat',
            'generation_trace': receipt,
            'source': 'deepseek_free',
            'answer': answer,
            'value_experience_id': experience_id,
            'value_reflection_used': bool(self.last_value_reflection),
            'value_reflection_packet': self.last_value_reflection_packet,
            'value_reflection_experience_ids': [
                record['experience_id']
                for record in (
                    self.last_value_reflection_packet or {}
                ).get('records', [])
            ],
            'think_mode': think_mode,
            'repetition_penalty': repetition_penalty,
            'no_repeat_ngram_size': no_repeat_ngram_size,
            'do_sample': bool(options['do_sample']),
            'temperature': (
                float(temperature)
                if options['do_sample']
                else None
            ),
            'top_p': (
                float(top_p)
                if options['do_sample']
                else None
            ),
            'top_k': (
                top_k
                if options['do_sample']
                else None
            ),
            'num_beams': num_beams,
            'candidate_count': candidate_count,
            'candidate_index': candidate_index,
            'candidate_scores': candidate_scores,
            'candidate_experience_id': self.last_candidate_experience_id,
            'candidates': (
                answers
                if candidate_count > 1
                else []
            ),
            'include_system': include_system,
            'provenance_mode': provenance_mode,
            'provenance_route': effective_provenance_mode,
            'provenance_facts': list(self.last_provenance_facts),
            'provenance_evidence': list(
                self.last_provenance_evidence
            ),
            'provenance_copy_ids': list(
                self.last_provenance_copy_ids
            ),
            'provenance_seed_ids': list(
                self.last_provenance_seed_ids
            ),
            'record_experience': record_experience,
            'structural_memory': structural_memory,
            'structural_history_mode': structural_history_mode,
            'structural_evidence_position': (
                structural_evidence_position
            ),
            'structural_miss': structural_miss,
            'structural_evidence_copy': (
                None
                if structural_evidence_copy_processor is None
                else {
                    'target_mass': (
                        structural_evidence_copy_processor.target_mass
                    ),
                    'strength': (
                        structural_evidence_copy_processor.strength
                    ),
                    'steps': len(
                        structural_evidence_copy_processor.gates
                    ),
                    'mean_gate': (
                        sum(structural_evidence_copy_processor.gates)
                        / len(structural_evidence_copy_processor.gates)
                    ),
                    'max_gate': max(
                        structural_evidence_copy_processor.gates
                    ),
                }
            ),
            'evidence_copy': (
                None
                if evidence_copy_processor is None
                else {
                    'target_mass': evidence_copy_processor.target_mass,
                    'strength': evidence_copy_processor.strength,
                    'steps': len(evidence_copy_processor.gates),
                    'mean_gate': (
                        sum(evidence_copy_processor.gates)
                        / len(evidence_copy_processor.gates)
                    ),
                    'max_gate': max(evidence_copy_processor.gates),
                }
            ),
            'free_layer_adapter_layers': sorted(
                self.free_layer_adapters
            ),
            'free_projection_adapters': sorted(
                self.free_projection_adapters
            ),
            'structural_evidence': structural_evidence,
        }

    @torch.no_grad()
    def free_answer_with_structured_memory(self, question, *, revision_lookup=False, compact_revision=False,
                                           revision_pairs=False, **kwargs):
        """Inject verified facts as evidence, then answer freely."""
        if type(revision_pairs) is not bool or (revision_pairs and (not revision_lookup or compact_revision)):
            raise ValueError('Revision pairs require standard revision lookup')
        if (type(revision_lookup) is not bool or type(compact_revision) is not bool
                or (compact_revision and not revision_lookup)):
            raise ValueError('Compact revision context requires explicit revision lookup')
        if revision_lookup:
            from spora.research_structured_revision import revision_evidence
            evidence = revision_evidence(self, question, include_miss=compact_revision or revision_pairs,
                                         allow_pair=revision_pairs)
            if compact_revision and evidence and evidence.get('memory_known'):
                evidence = {**evidence, 'revision_context': 'compact'}
        else:
            evidence = self.structured_memory_answer(question)
        if evidence is None or not isinstance(evidence.get('answer'), str):
            if kwargs.get('structural_evidence_copy'):
                kwargs = {
                    **kwargs,
                    'structural_evidence_copy': False,
                }
            # Pair diagnostics describe retrieval, not a directive or prompt for the reader.
            miss = evidence if revision_lookup else self.structured_memory_miss(question)
            result = self.free_answer(
                question,
                structural_miss=None if revision_pairs else miss,
                **kwargs,
            )
            result['structural_evidence'] = None
            result['structural_miss'] = miss
            return result
        result = self.free_answer(
            question,
            structural_evidence=evidence,
            **kwargs,
        )
        result['structural_evidence'] = evidence
        result['structural_miss'] = None
        return result

    @torch.no_grad()
    def answer(self, question, *, identity_guard=None):
        if not isinstance(question, str) or not question.strip():
            raise ValueError('A nonempty Chinese question is required')
        features, masks = extract(self.base, self.tokenizer, [question], batch_size=1)
        qvec = pool(features, masks).float()
        token_vec = torch.cat([F.layer_norm(features[:, i].float(), (features.shape[-1],))
                               for i in range(2)], dim=-1)
        locator = nn.Linear(token_vec.shape[-1], 1).eval()
        locator.load_state_dict(self.router['locator_state'], strict=True)
        entity = nn.Linear(qvec.shape[-1], 1).eval()
        entity.load_state_dict(self.entity_data['gate_state'], strict=True)
        intent = nn.Linear(qvec.shape[-1], 1).eval()
        intent.load_state_dict(self.intent_data['state'], strict=True)
        time_logits = self.temporal(qvec)
        probabilities = time_logits.softmax(-1)[0]
        winner = int(probabilities.argmax())
        temporal_intent = (winner if winner != 3 and
                           float(probabilities[:3].max()) >= self.temporal_data['threshold'] else 3)
        temporal_intent = constrain_temporal_intent(
            question, temporal_intent, preserve_abstain=isinstance(self.temporal, TemporalAgreement))
        selected, single = single_span_mask(
            locator(token_vec).squeeze(-1).sigmoid()[0], masks[0], self.router['locator_threshold'])
        intent_logit = float(intent(qvec).squeeze(-1)[0])
        entity_score = float(entity(qvec).squeeze(-1)[0].sigmoid())
        result = {'question': question, 'accepted': False, 'answer': None,
                  'temporal_intent': temporal_intent, 'intent_logit': intent_logit,
                  'entity_score': entity_score}
        if not any(anchor in question for anchor in MEMORY_DOMAIN_ANCHORS):
            result['reason'] = 'unsupported_memory_predicate'
            return result
        if any(attribute in question for attribute in UNSUPPORTED_BEVERAGE_ATTRIBUTES):
            result['reason'] = 'unsupported_memory_attribute'
            return result
        intent_confident = intent_logit >= self.intent_data['threshold']
        intent_recovered = (intent_logit >= getattr(self, 'read_intent_recovery_floor', READ_INTENT_RECOVERY_FLOOR)
                            and entity_score >= self.entity_data['gate_threshold'] and single)
        if not intent_confident and not intent_recovered:
            result['reason'] = 'not_confident_read_intent'
            result['intent_recovered'] = False
            return result
        result['intent_recovered'] = not intent_confident
        if entity_score < self.entity_data['gate_threshold']:
            result['reason'] = 'not_single_entity'
            return result
        if temporal_intent == 3:
            result['reason'] = 'ambiguous_temporal'
            return result
        if not single:
            result['reason'] = 'no_single_name_span'
            return result
        v = pooled(features, selected.unsqueeze(0))
        indices, similarities = predict(v, self.router['projection'], self.bases)
        result['indices'] = indices[0].tolist()
        result['similarities'] = similarities[0].tolist()
        if not bool(indices[0, 0] == indices[0, 1]
                    and (similarities[0] >= self.entity_data['address_threshold']).all()):
            result['reason'] = 'name_binding_rejected'
            return result
        key = int(indices[0, 0])
        # Experimental opt-in only: reject before inspecting memory state or
        # generating. The caller must supply trustworthy enrollment and span
        # verification; the default route has no such guard.
        if identity_guard is not None:
            if isinstance(identity_guard, ConsensusIdentityReadGuard):
                authorized = identity_guard.authorize_features(question, selected, key, features, masks)
            else:
                authorized = identity_guard.authorize(question, selected, key)
            if authorized is not True:
                result['reason'] = 'identity_guard_rejected'
                return result
        organism, state = self.organism, self.state
        if current_memory_status(organism, state, key)['status'] != 'known':
            result['reason'] = 'unknown_memory'
            return result
        mode = 'current' if temporal_intent == 0 else 'past' if temporal_intent == 1 else 'later'
        selection = _select_effective_memory_event(
            organism,
            state,
            key,
            mode,
        )
        result['memory_event_selection'] = selection
        if selection is not None and selection['status'] != 'experimental_candidate':
            result['reason'] = 'memory_event_abstain'
            return result
        event_time = None if selection is None else selection['event_time']
        args, memory_logits = _prepare_memory_read(organism, state, key, mode, event_time)
        if not _supported_beverage_evidence(memory_logits, organism.config.value_count):
            result['reason'] = 'unsupported_memory_value'
            return result
        prefix = closed_think_inputs(self.tokenizer, question, 'cuda')
        ids = self.decoder.generate(**prefix, **args, memory_output_logits=memory_logits,
                                    max_new_tokens=32, do_sample=False,
                                    pad_token_id=self.tokenizer.pad_token_id,
                                    eos_token_id=self.tokenizer.eos_token_id)
        tail = ids[0, prefix['input_ids'].shape[1]:]
        result['accepted'], result['reason'], result['output_retry'] = True, 'routed', False
        result['answer'] = self.tokenizer.decode(tail, skip_special_tokens=True).strip()
        result['key'] = key
        return result


def load_free_output_adapter(base, path):
    bundle = load_free_adapter_bundle(
        base,
        path,
        expected_base_sha256=WEIGHT_SHA,
    )
    adapter = bundle['output_head']
    if adapter is None:
        raise ValueError('Output head adapter is missing')
    return adapter


def load_raw_free_chat(*, base_loader=None, value_store=None, device='cuda',
                       torch_dtype='float16',
                       free_output_adapter_path=None, free_adapter_path=None,
                       provenance_memory_path=None):
    """Load protected base weights without SPORA integrated replacements."""

    configure_cuda_reduction_precision()
    if free_output_adapter_path is not None and free_adapter_path is not None:
        raise ValueError('Use one free adapter path')
    if sha(MODEL / 'model.safetensors') != WEIGHT_SHA:
        raise ValueError('Protected base model unavailable')
    if device not in {'cuda', 'cpu'}:
        raise ValueError('Free chat device must be cuda or cpu')
    if torch_dtype not in {'float16', 'float32'}:
        raise ValueError('Free chat dtype must be float16 or float32')
    dtype = {
        'float16': torch.float16,
        'float32': torch.float32,
    }[torch_dtype]
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL,
        local_files_only=True,
        trust_remote_code=False,
    )
    if base_loader is None:
        base = AutoModelForCausalLM.from_pretrained(
            MODEL,
            local_files_only=True,
            trust_remote_code=False,
            torch_dtype=dtype,
            attn_implementation='sdpa',
        ).to(device).eval()
    else:
        base = base_loader().eval()
    base.requires_grad_(False)
    adapter_path = (
        free_adapter_path
        if free_adapter_path is not None
        else free_output_adapter_path
    )
    free_bundle = (
        None
        if adapter_path is None
        else load_free_adapter_bundle(
            base,
            adapter_path,
            expected_base_sha256=WEIGHT_SHA,
        )
    )
    chat = object.__new__(SporaChat)
    chat.base = base
    chat.tokenizer = tokenizer
    chat.value_store = value_store
    chat.reflection_evidence_policy = 'feedback_only'
    chat.free_history = []
    chat.last_value_experience_id = None
    chat.last_value_reflection = ''
    chat.last_value_reflection_packet = None
    chat.last_candidates = []
    chat.last_candidate_index = None
    chat.last_candidate_experience_id = None
    chat.provenance_memory = (
        None
        if provenance_memory_path is None
        else ProvenanceMemory.load(
            provenance_memory_path,
            base.get_input_embeddings().weight.detach(),
            tokenizer,
        )
    )
    chat.last_provenance_facts = []
    chat.last_provenance_evidence = []
    chat.last_provenance_copy_ids = []
    chat.last_provenance_seed_ids = []
    chat.last_provenance_route = 'off'
    chat.free_output_adapter = (
        None if free_bundle is None else free_bundle['output_head']
    )
    chat.free_layer_adapters = (
        {} if free_bundle is None else free_bundle['layers']
    )
    chat.free_projection_adapters = (
        {} if free_bundle is None else free_bundle['projections']
    )
    chat.free_device = device
    chat.free_torch_dtype = torch_dtype
    return chat


def load_structural_free_chat(
    *,
    checkpoint,
    base_loader=None,
    value_store=None,
    device='cuda',
    torch_dtype='float16',
    provenance_memory_path=None,
    journal=False,
    chunked_relations=False,
    snapshot_every=0,
    snapshot_keep=2,
):
    """Load DeepSeek with SPORA layers while using the free-answer interface."""

    configure_cuda_reduction_precision()
    if type(snapshot_every) is not int or snapshot_every < 0:
        raise ValueError('Structural snapshot interval must be nonnegative')
    if type(snapshot_keep) is not int or snapshot_keep < 1:
        raise ValueError('Structural snapshot retention must be positive')
    checkpoint = Path(checkpoint)
    profile = checkpoint
    if sha(MODEL / 'model.safetensors') != WEIGHT_SHA:
        raise ValueError('Protected base model unavailable')
    if not checkpoint.exists():
        raise ValueError('Structural checkpoint unavailable')
    manifest = None
    active_checkpoint = checkpoint
    if journal:
        manifest = load_profile_manifest(profile)
        if manifest is not None:
            active_checkpoint = manifest['checkpoint_path']
    if not active_checkpoint.is_file():
        raise ValueError('Active structural checkpoint unavailable')
    if device not in {'cuda', 'cpu'}:
        raise ValueError('Structural chat device must be cuda or cpu')
    if torch_dtype not in {'float16', 'float32'}:
        raise ValueError('Structural chat dtype must be float16 or float32')
    dtype = {
        'float16': torch.float16,
        'float32': torch.float32,
    }[torch_dtype]
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL,
        local_files_only=True,
        trust_remote_code=False,
    )
    if base_loader is None:
        base = AutoModelForCausalLM.from_pretrained(
            MODEL,
            local_files_only=True,
            trust_remote_code=False,
            torch_dtype=dtype,
            attn_implementation='sdpa',
        ).to(device).eval()
    else:
        base = base_loader().eval()
    base.requires_grad_(False)
    decoder, organism, state = load_integrated(
        active_checkpoint,
        base,
        MODEL,
        individual_device=device,
    )
    chat = SporaChat(
        base,
        tokenizer,
        decoder,
        organism,
        state,
        (None, None, None, None, None),
        value_store=value_store,
    )
    chat.profile_pointer_path = profile.resolve()
    chat.working_checkpoint_path = active_checkpoint.resolve()
    chat.structural_checkpoint_sha256 = sha(active_checkpoint)
    chat.persist_structural_profile = True
    chat.chunked_relations = chunked_relations
    chat.structural_manifest_generation = (
        0 if manifest is None else manifest['generation']
    )
    chat.structural_manifest_sha256 = (
        None if manifest is None else manifest['sha256']
    )
    chat.structural_snapshot_every = snapshot_every
    chat.structural_snapshot_keep = snapshot_keep
    if journal:
        journal_file = (
            manifest['journal_path']
            if manifest is not None
            else ensure_journal(
                active_checkpoint,
                chat.structural_checkpoint_sha256,
            )
        )
        loaded_journal = load_journal(
            journal_file,
            chat.structural_checkpoint_sha256,
        )
        for row in loaded_journal['events']:
            chat.replay_structural_journal_event(row['event'])
        chat.structural_journal_path = journal_file
        chat.structural_journal_events = loaded_journal['event_count']
        chat._working_sha256 = loaded_journal['digest']
    else:
        chat._working_sha256 = chat.structural_checkpoint_sha256
    chat.provenance_memory = (
        None
        if provenance_memory_path is None
        else ProvenanceMemory.load(
            provenance_memory_path,
            base.get_input_embeddings().weight.detach(),
            tokenizer,
        )
    )
    chat.free_device = device
    chat.free_torch_dtype = torch_dtype
    chat.reflection_evidence_policy = 'feedback_only'
    return chat


def attach_structural_selector(chat, path, *, gain=16.0):
    if not isinstance(chat, SporaChat) or chat.decoder is None:
        raise ValueError('Structural chat is required')
    if (
        isinstance(gain, bool)
        or not isinstance(gain, (int, float))
        or not 0 < gain <= 256
    ):
        raise ValueError('Structural memory gain is invalid')
    from scripts.deepseek_pooled_address import PooledAddress

    payload = torch.load(
        Path(path),
        map_location='cpu',
        weights_only=True,
    )
    if payload.get('format') != (
        'deepseek-spora-structural-question-address-v1'
    ):
        raise ValueError('Unsupported structural selector')
    if payload.get('key_count') != chat.organism.config.key_count:
        raise ValueError('Selector key count mismatch')
    selector = PooledAddress(
        chat.base.config.hidden_size,
        payload['memory_width'],
    ).to(next(chat.base.parameters()).device)
    selector.load_state_dict(payload['selector'], strict=True)
    selector.eval()
    chat.structural_selector = selector
    chat.structural_known_names = tuple(payload.get('known_names', []))
    chat.structural_bases = [
        F.normalize(
            site.current_basis.to(
                next(chat.base.parameters()).device
            ).float(),
            dim=-1,
        )
        for site in chat.organism.memories
    ]
    chat.structural_memory_gain = float(gain)
    return payload


def load_chat(*, base_loader=None, natural_write_heads_path=None, value_store=None,
              free_output_adapter_path=None, free_adapter_path=None):
    configure_cuda_reduction_precision()
    if free_output_adapter_path is not None and free_adapter_path is not None:
        raise ValueError('Use one free adapter path')
    if sha(MODEL/'model.safetensors') != WEIGHT_SHA or not CHECKPOINT.exists():
        raise ValueError('Protected model or integrated checkpoint unavailable')
    checkpoint = WORKING_CHECKPOINT if WORKING_CHECKPOINT.exists() else CHECKPOINT
    working_sha = sha(checkpoint) if checkpoint == WORKING_CHECKPOINT else None
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    if base_loader is None:
        base = AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False,
                                                    torch_dtype=torch.float16, attn_implementation='sdpa').to('cuda').eval()
    else:
        # Research seam: the caller owns in-memory base-weight provenance.
        base = base_loader().eval()
    base.requires_grad_(False)
    decoder, organism, state = load_integrated(checkpoint, base, MODEL, individual_device='cuda')
    router_report = json.loads((ROUTER/'result.json').read_text(encoding='utf-8'))
    entity_report = json.loads((ENTITY/'result.json').read_text(encoding='utf-8'))
    intent_report = json.loads((INTENT/'result.json').read_text(encoding='utf-8'))
    for path, expected in ((ROUTER/'router.pt', router_report['router_sha256']),
                           (ENTITY/'gate.pt', entity_report['gate_sha256']),
                           (INTENT/'intent.pt', intent_report['intent_sha256'])):
        if sha(path) != expected:
            raise ValueError('Router artifact digest mismatch')
    router = torch.load(ROUTER/'router.pt', map_location='cpu', weights_only=True)
    entity_data = torch.load(ENTITY/'gate.pt', map_location='cpu', weights_only=True)
    intent_data = torch.load(INTENT/'intent.pt', map_location='cpu', weights_only=True)
    temporal_report = json.loads((TEMPORAL.parent/'result.json').read_text(encoding='utf-8'))
    if sha(TEMPORAL) != temporal_report['temporal_sha256']:
        raise ValueError('Temporal artifact digest mismatch')
    temporal_data = torch.load(TEMPORAL, map_location='cpu', weights_only=True)
    replacements = {i: layer for i, layer in enumerate(base.model.layers)
                    if isinstance(layer, SPORALayerReplacement)}
    variant = replacement_feature_variant_sha256(MODEL, replacements)
    router_sha, entity_sha = sha(ROUTER/'router.pt'), sha(ENTITY/'gate.pt')
    provenance_errors = []
    if router.get('format') != 'spora-recalibrated-name-router-v1': provenance_errors.append('router_format')
    if router.get('base_sha256') != WEIGHT_SHA: provenance_errors.append('router_base')
    if router.get('feature_config_sha256') != feature_files_sha256(MODEL): provenance_errors.append('router_config')
    if router.get('feature_variant_sha256') != variant: provenance_errors.append('router_variant')
    if router.get('basis_sha256') != address_basis_sha256(organism): provenance_errors.append('router_basis')
    if router.get('feature_layers') != [6, 18]: provenance_errors.append('router_layers')
    if entity_data.get('format') != 'spora-single-entity-gate-v1': provenance_errors.append('entity_format')
    if entity_data.get('router_sha256') != router_sha: provenance_errors.append('entity_router')
    if entity_data.get('feature_variant_sha256') != variant: provenance_errors.append('entity_variant')
    if intent_data.get('format') != 'spora-finite-read-intent-v1': provenance_errors.append('intent_format')
    if intent_data.get('base_sha256') != WEIGHT_SHA: provenance_errors.append('intent_base')
    if intent_data.get('router_sha256') != router_sha: provenance_errors.append('intent_router')
    if intent_data.get('entity_gate_sha256') != entity_sha: provenance_errors.append('intent_entity')
    if intent_data.get('feature_variant_sha256') != variant: provenance_errors.append('intent_variant')
    if temporal_data.get('format') != 'spora-bounded-temporal-gate-v1': provenance_errors.append('temporal_format')
    if temporal_data.get('base_sha256') != WEIGHT_SHA: provenance_errors.append('temporal_base')
    if temporal_data.get('feature_variant_sha256') != variant: provenance_errors.append('temporal_variant')
    if temporal_data.get('classes') != ['current', 'past', 'later', 'abstain']: provenance_errors.append('temporal_classes')
    if provenance_errors:
        raise ValueError('Runtime router and individual provenance mismatch: ' + ','.join(provenance_errors))
    temporal_width = temporal_data['state']['weight'].shape[1]
    temporal = nn.Linear(temporal_width, 4).eval()
    temporal.load_state_dict(temporal_data['state'], strict=True)
    if ((checkpoint == WORKING_CHECKPOINT and sha(WORKING_CHECKPOINT) != working_sha)
            or (checkpoint == CHECKPOINT and WORKING_CHECKPOINT.exists())):
        raise RevisionConflict('Working checkpoint changed during load; retry')
    natural_write_heads = None
    if natural_write_heads_path is not None:
        natural_write_heads = load_natural_write_heads(
            natural_write_heads_path, base, MODEL, CHECKPOINT,
            device=torch.device('cpu'))
    adapter_path = (
        free_adapter_path
        if free_adapter_path is not None
        else free_output_adapter_path
    )
    free_bundle = (
        None
        if adapter_path is None
        else load_free_adapter_bundle(
            base,
            adapter_path,
            expected_base_sha256=WEIGHT_SHA,
        )
    )
    return SporaChat(base, tokenizer, decoder, organism, state,
                     (router, entity_data, intent_data, temporal, temporal_data),
                     working_sha256=working_sha,
                     natural_write_heads=natural_write_heads,
                     value_store=value_store,
                     free_output_adapter=(
                         None if free_bundle is None
                         else free_bundle['output_head']
                     ),
                     free_layer_adapters=(
                         None if free_bundle is None
                         else free_bundle['layers']
                     ),
                     free_projection_adapters=(
                         None if free_bundle is None
                         else free_bundle['projections']
                     ))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--question')
    parser.add_argument('--free-question')
    parser.add_argument(
        '--structured-free-question',
        help='Free answer with matching structured memory as evidence',
    )
    parser.add_argument('--free', action='store_true',
                        help='Use uncensored free chat instead of finite memory routing')
    parser.add_argument('--max-free-tokens', type=int, default=512)
    parser.add_argument(
        '--think-mode',
        choices=('raw', 'closed'),
        default='raw',
    )
    parser.add_argument('--free-repetition-penalty', type=float, default=1.0)
    parser.add_argument('--free-no-repeat-ngram', type=int, default=0)
    parser.add_argument('--free-do-sample', action='store_true')
    parser.add_argument('--free-temperature', type=float, default=0.6)
    parser.add_argument('--free-top-p', type=float, default=0.95)
    parser.add_argument('--free-top-k', type=int, default=0)
    parser.add_argument('--free-num-beams', type=int, default=1)
    parser.add_argument('--free-candidate-count', type=int, default=1)
    parser.add_argument(
        '--free-candidate-negative-weight',
        type=float,
        default=1.25,
    )
    parser.add_argument('--free-no-system', action='store_true')
    parser.add_argument(
        '--free-provenance-context',
        choices=tuple(PROVENANCE_MODES),
        default='auto',
    )
    parser.add_argument('--free-adapter', type=Path)
    parser.add_argument('--free-output-adapter', type=Path)
    parser.add_argument(
        '--structural-checkpoint',
        type=Path,
        default=(
            ROOT
            / 'runs/research/deepseek-spora-structural-reply-output-v2/integrated.pt'
        ),
    )
    parser.add_argument(
        '--structural-profile',
        type=Path,
        help='Persistent structural checkpoint; created from --structural-checkpoint when absent',
    )
    parser.add_argument('--structural-selector', type=Path)
    parser.add_argument('--structural-memory-gain', type=float, default=16.0)
    parser.add_argument(
        '--structural-history-mode',
        choices=('full', 'user_only', 'none'),
        default='full',
    )
    parser.add_argument(
        '--structural-evidence-position',
        choices=('before_question', 'after_question', 'system'),
        default='before_question',
    )
    parser.add_argument('--structural-evidence-copy', action='store_true')
    parser.add_argument(
        '--structural-evidence-copy-target-mass',
        type=float,
        default=0.20,
    )
    parser.add_argument(
        '--structural-evidence-copy-strength',
        type=float,
        default=3.0,
    )
    parser.add_argument(
        '--structural-snapshot-every',
        type=int,
        default=64,
        help='Automatically snapshot after this many journal events; 0 disables',
    )
    parser.add_argument(
        '--structural-snapshot-keep',
        type=int,
        default=2,
        help='Number of newest snapshot generations to retain',
    )
    parser.add_argument(
        '--provenance-memory',
        type=Path,
        default=(
            DEFAULT_PROVENANCE_MEMORY
            if DEFAULT_PROVENANCE_MEMORY.exists()
            else None
        ),
    )
    parser.add_argument('--value-journal', type=Path,
                        default=ROOT/'runs/deepseek-free-profile/value-experience.jsonl')
    parser.add_argument('--trace-witness-root', type=Path,
                        default=ROOT/'runs/deepseek-free-profile/trace-witness')
    parser.add_argument('--observe', nargs=2, type=int, metavar=('KEY', 'VALUE'))
    parser.add_argument('--observe-text', help='Opt-in natural-language observation; requires --natural-write-heads')
    parser.add_argument('--preview-observation', action='store_true',
                        help='Parse --observe-text and evaluate write rules without saving')
    parser.add_argument('--natural-write-heads', type=Path,
                        help='Research-only natural write head bundle')
    parser.add_argument('--source', default=None, choices=('direct', 'report', 'inference', 'simulation'))
    parser.add_argument('--quality', type=float, default=1.0)
    parser.add_argument('--read-intent-floor', type=float, default=None,
                        help='Research-only per-instance read recovery floor override')
    args = parser.parse_args()
    if args.free_adapter and args.free_output_adapter:
        parser.error('--free-adapter and --free-output-adapter are mutually exclusive')
    if (
        not 1 <= args.free_candidate_count <= 8
        or not 0 <= args.free_candidate_negative_weight <= 4
        or args.structural_snapshot_every < 0
        or args.structural_snapshot_keep < 1
    ):
        parser.error('Free candidate or structural snapshot settings are invalid')
    if args.observe_text and args.natural_write_heads is None:
        parser.error('--observe-text requires --natural-write-heads')
    if args.preview_observation and (not args.observe_text or args.observe is not None):
        parser.error('--preview-observation requires --observe-text and cannot be combined with --observe')
    run_free = (
        args.free_question is not None
        or args.structured_free_question is not None
        or args.free
    )
    trace_path = args.value_journal.with_suffix('.generation.sqlite3')
    value_store = ValueExperienceStore(
        args.value_journal,
        before_append=(lambda event: witness_value(trace_path, args.value_journal, event)) if run_free else None,
    )
    if args.structural_selector is not None and not run_free:
        parser.error('--structural-selector requires free mode')
    if (
        args.structured_free_question is not None
        and args.structural_selector is None
    ):
        parser.error(
            '--structured-free-question requires --structural-selector'
        )
    if args.structural_profile is not None and args.structural_selector is None:
        parser.error('--structural-profile requires --structural-selector')
    if run_free:
        if args.structural_selector is None:
            chat = load_raw_free_chat(
                value_store=value_store,
                free_output_adapter_path=args.free_output_adapter,
                free_adapter_path=args.free_adapter,
                provenance_memory_path=args.provenance_memory,
            )
        else:
            structural_checkpoint = args.structural_checkpoint
            if args.structural_profile is not None:
                structural_checkpoint = prepare_structural_profile(
                    args.structural_checkpoint,
                    args.structural_profile,
                )
            chat = load_structural_free_chat(
                checkpoint=structural_checkpoint,
                value_store=value_store,
                provenance_memory_path=args.provenance_memory,
                journal=args.structural_profile is not None,
                snapshot_every=args.structural_snapshot_every,
                snapshot_keep=args.structural_snapshot_keep,
            )
            attach_structural_selector(
                chat,
                args.structural_selector,
                gain=args.structural_memory_gain,
            )
    else:
        chat = load_chat(
            natural_write_heads_path=args.natural_write_heads,
            value_store=value_store,
            free_output_adapter_path=args.free_output_adapter,
            free_adapter_path=args.free_adapter,
        )
    if run_free:
        witness_root = args.trace_witness_root
        witness_root.mkdir(parents=True, exist_ok=True)
        witness = SubprocessWitness(command=[
            sys.executable, str(ROOT/'scripts/spora_trace_witness_authority.py'),
            '--state', str(witness_root/'state.json'),
            '--private-key', str(witness_root/'private.pem'),
            '--public-key', str(witness_root/'public.pem'),
        ])
        public_record = witness_root/'public.json'
        if public_record.exists():
            recorded = json.loads(public_record.read_text(encoding='utf-8'))
            if (recorded.get('public_key') != witness.public_key_hex
                    or recorded.get('fingerprint') != witness.fingerprint):
                witness.close()
                raise ValueError('Trace witness public key changed')
        else:
            public_record.write_text(json.dumps({
                'format': 'spora-trace-witness-public-v1',
                'public_key': witness.public_key_hex,
                'fingerprint': witness.fingerprint,
            }, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        runtime_files = {
            'base.config': MODEL/'config.json',
            'base.generation_config': MODEL/'generation_config.json',
            'base.weights': MODEL/'model.safetensors',
            'base.tokenizer': MODEL/'tokenizer.json',
            'base.tokenizer_config': MODEL/'tokenizer_config.json',
            'runtime.config': ROOT/'configs/spora-free-chat-runtime-v1.json',
            'runtime.entrypoint': Path(__file__),
            'runtime.generation_trace': ROOT/'spora/generation_trace.py',
            'runtime.runtime_binding': ROOT/'spora/runtime_binding.py',
            'runtime.trace_witness': ROOT/'spora/trace_witness.py',
            'runtime.witness_authority': ROOT/'scripts/spora_trace_witness_authority.py',
        }
        if args.provenance_memory is not None:
            runtime_files['component.provenance_memory'] = args.provenance_memory
        if args.free_adapter is not None:
            runtime_files['component.free_adapter'] = args.free_adapter
        if args.free_output_adapter is not None:
            runtime_files['component.free_output_adapter'] = args.free_output_adapter
        if args.structural_selector is not None:
            runtime_files['component.structural_selector'] = args.structural_selector
        if args.structural_profile is not None:
            runtime_files['component.structural_profile'] = args.structural_profile
        if getattr(chat, 'working_checkpoint_path', None) is not None:
            runtime_files['component.structural_checkpoint'] = chat.working_checkpoint_path
        runtime_values = {
            'base_weight_sha256': WEIGHT_SHA,
            'witness_fingerprint': witness.fingerprint,
        }
        runtime_binding_path = witness_root/'runtime-binding.json'
        expected_binding = create_binding(ROOT, runtime_files, runtime_values)
        if runtime_binding_path.exists():
            runtime_binding, runtime_binding_sha256 = load_binding(runtime_binding_path)
            verify_binding(runtime_binding, ROOT, expected_values=runtime_values)
            if runtime_binding != expected_binding:
                raise ValueError('Runtime binding definition changed')
        else:
            runtime_binding_sha256 = save_binding(runtime_binding_path, expected_binding)
        chat.generation_witness = witness
        chat.generation_witness_fingerprint = witness.fingerprint
        chat.generation_runtime_binding_sha256 = runtime_binding_sha256
        chat.require_generation_witness = True
        atexit.register(witness.close)
        chat.generation_trace_path = trace_path
    if args.read_intent_floor is not None:
        if not math.isfinite(args.read_intent_floor):
            parser.error('--read-intent-floor must be finite')
        chat.read_intent_recovery_floor = args.read_intent_floor
    if args.observe is not None:
        key, value = args.observe
        result = chat.observe_sourced(
            key,
            value,
            args.source or 'direct',
            args.quality,
        )
        print(json.dumps({
            **result,
            **structural_profile_status(chat),
        }, ensure_ascii=False))
        return
    if args.observe_text:
        print(json.dumps(chat.observe_text(args.observe_text, source=args.source or 'unknown',
                                           quality=args.quality, preview=args.preview_observation), ensure_ascii=False))
        return
    if args.question:
        if args.free and args.structural_selector is not None:
            print(json.dumps(
                chat.structural_memory_answer(args.question),
                ensure_ascii=False,
            ))
            return
        if args.free:
            print(json.dumps(chat.free_answer(
                args.question,
                max_new_tokens=args.max_free_tokens,
                think_mode=args.think_mode,
                repetition_penalty=args.free_repetition_penalty,
                no_repeat_ngram_size=args.free_no_repeat_ngram,
                do_sample=args.free_do_sample,
                temperature=args.free_temperature,
                top_p=args.free_top_p,
                top_k=args.free_top_k,
                num_beams=args.free_num_beams,
                include_system=not args.free_no_system,
                provenance_mode=args.free_provenance_context,
                candidate_count=args.free_candidate_count,
                candidate_negative_weight=args.free_candidate_negative_weight,
            ), ensure_ascii=False))
            return
        print(json.dumps(chat.answer(args.question), ensure_ascii=False))
        return
    if args.structured_free_question:
        print(json.dumps(
            chat.free_answer_with_structured_memory(
                args.structured_free_question,
                max_new_tokens=args.max_free_tokens,
                think_mode=args.think_mode,
                repetition_penalty=args.free_repetition_penalty,
                no_repeat_ngram_size=args.free_no_repeat_ngram,
                do_sample=args.free_do_sample,
                temperature=args.free_temperature,
                top_p=args.free_top_p,
                top_k=args.free_top_k,
                num_beams=args.free_num_beams,
                include_system=not args.free_no_system,
                provenance_mode=args.free_provenance_context,
                candidate_count=args.free_candidate_count,
                candidate_negative_weight=(
                    args.free_candidate_negative_weight
                ),
                structural_history_mode=args.structural_history_mode,
                structural_evidence_position=(
                    args.structural_evidence_position
                ),
                structural_evidence_copy=args.structural_evidence_copy,
                structural_evidence_copy_target_mass=(
                    args.structural_evidence_copy_target_mass
                ),
                structural_evidence_copy_strength=(
                    args.structural_evidence_copy_strength
                ),
            ),
            ensure_ascii=False,
        ))
        return
    if args.free_question:
        if args.structural_selector is not None:
            print(json.dumps(
                chat.structural_memory_answer(args.free_question),
                ensure_ascii=False,
            ))
            return
        print(json.dumps(chat.free_answer(
            args.free_question,
            max_new_tokens=args.max_free_tokens,
            think_mode=args.think_mode,
            repetition_penalty=args.free_repetition_penalty,
            no_repeat_ngram_size=args.free_no_repeat_ngram,
            do_sample=args.free_do_sample,
            temperature=args.free_temperature,
            top_p=args.free_top_p,
            top_k=args.free_top_k,
            num_beams=args.free_num_beams,
            include_system=not args.free_no_system,
            provenance_mode=args.free_provenance_context,
            candidate_count=args.free_candidate_count,
            candidate_negative_weight=args.free_candidate_negative_weight,
        ), ensure_ascii=False))
        return
    for line in sys.stdin:
        question = line.strip()
        if question:
            if (
                args.free
                and args.structural_selector is not None
                and question.startswith('/structured-relation-read')
            ):
                try:
                    entity, relation, revision = (
                        parse_structured_relation_read_command(question)
                    )
                    record = chat.read_structured_relation(
                        entity,
                        relation,
                        as_of_revision=revision,
                    )
                    result = {
                        'kind': 'structured_relation_record',
                        'entity': entity,
                        'relation': relation,
                        'as_of_revision': revision,
                        'record': record,
                    }
                except ValueError as error:
                    result = {
                        'kind': 'structured_relation_error',
                        'reason': str(error),
                    }
                print(json.dumps(result, ensure_ascii=False), flush=True)
                continue
            if (
                args.free
                and args.structural_selector is not None
                and question.startswith('/structured-relation ')
            ):
                try:
                    command = parse_structured_relation_write_command(
                        question
                    )
                    if command is None:
                        raise ValueError('Invalid structured relation command')
                    result = chat.observe_structured_relation(**command)
                    result = {
                        'kind': 'structured_relation_write',
                        **result,
                        **structural_profile_status(chat),
                    }
                except ValueError as error:
                    result = {
                        'kind': 'structured_relation_error',
                        'reason': str(error),
                    }
                print(json.dumps(result, ensure_ascii=False), flush=True)
                continue
            if (
                args.free
                and args.structural_selector is not None
                and question.startswith('/structured-read')
            ):
                try:
                    key = parse_structured_read_command(question)
                    record = chat.read_structured_text(key)
                    result = {
                        'kind': 'structured_text_record',
                        'key': key,
                        'record': record,
                    }
                except ValueError as error:
                    result = {
                        'kind': 'structured_text_error',
                        'reason': str(error),
                    }
                print(json.dumps(result, ensure_ascii=False), flush=True)
                continue
            if (
                args.free
                and args.structural_selector is not None
                and question.startswith('/structured ')
            ):
                try:
                    command = parse_structured_write_command(question)
                    if command is None:
                        raise ValueError('Invalid structured text command')
                    result = chat.observe_structured_text(**command)
                    result = {
                        'kind': 'structured_text_write',
                        **result,
                        **structural_profile_status(chat),
                    }
                except ValueError as error:
                    result = {
                        'kind': 'structured_text_error',
                        'reason': str(error),
                    }
                print(json.dumps(result, ensure_ascii=False), flush=True)
                continue
            if (
                args.free
                and args.structural_selector is not None
                and question.startswith('/observe')
            ):
                try:
                    command = parse_structural_observe_command(question)
                    if command is None:
                        raise ValueError('Invalid structural observation')
                    result = chat.observe_sourced(*command)
                    result = {
                        **result,
                        **structural_profile_status(chat),
                    }
                except ValueError as error:
                    result = {
                        'kind': 'structural_observe_error',
                        'reason': str(error),
                    }
                print(json.dumps(result, ensure_ascii=False), flush=True)
                continue
            if (
                args.free
                and args.structural_selector is not None
                and question == '/snapshot'
            ):
                try:
                    result = {
                        'kind': 'structural_profile_snapshot',
                        **chat.snapshot_structural_profile(),
                    }
                except (OSError, ValueError, RevisionConflict) as error:
                    result = {
                        'kind': 'structural_snapshot_error',
                        'reason': str(error),
                    }
                print(json.dumps(result, ensure_ascii=False), flush=True)
                continue
            if (
                args.free
                and args.structural_selector is not None
                and question == '/profile'
            ):
                print(json.dumps({
                    'kind': 'structural_profile_status',
                    **structural_profile_status(chat),
                    'known_entities': len(chat.structural_known_names),
                }, ensure_ascii=False), flush=True)
                continue
            if (
                args.free
                and args.structural_selector is not None
                and question.startswith('/memory-chat ')
            ):
                try:
                    result = chat.free_answer_with_structured_memory(
                        question[len('/memory-chat '):],
                        max_new_tokens=args.max_free_tokens,
                        think_mode=args.think_mode,
                        repetition_penalty=args.free_repetition_penalty,
                        no_repeat_ngram_size=args.free_no_repeat_ngram,
                        do_sample=args.free_do_sample,
                        temperature=args.free_temperature,
                        top_p=args.free_top_p,
                        top_k=args.free_top_k,
                        num_beams=args.free_num_beams,
                        include_system=not args.free_no_system,
                        provenance_mode=args.free_provenance_context,
                        candidate_count=args.free_candidate_count,
                        candidate_negative_weight=(
                            args.free_candidate_negative_weight
                        ),
                        structural_history_mode=(
                            args.structural_history_mode
                        ),
                        structural_evidence_position=(
                            args.structural_evidence_position
                        ),
                        structural_evidence_copy=(
                            args.structural_evidence_copy
                        ),
                        structural_evidence_copy_target_mass=(
                            args.structural_evidence_copy_target_mass
                        ),
                        structural_evidence_copy_strength=(
                            args.structural_evidence_copy_strength
                        ),
                    )
                except ValueError as error:
                    result = {
                        'kind': 'structural_memory_chat_error',
                        'reason': str(error),
                    }
                print(json.dumps(result, ensure_ascii=False), flush=True)
                continue
            if (
                args.free
                and args.structural_selector is not None
                and question.startswith('/memory ')
            ):
                try:
                    result = chat.structural_memory_answer(
                        question[len('/memory '):],
                    )
                except ValueError as error:
                    result = {
                        'kind': 'structural_memory_error',
                        'reason': str(error),
                    }
                print(json.dumps(result, ensure_ascii=False), flush=True)
                continue
            if args.free and question.startswith('/outcome'):
                try:
                    command = parse_outcome_command(question)
                    if command is None:
                        raise ValueError('Invalid outcome command')
                    result = chat.record_last_outcome(**command)
                except ValueError as error:
                    result = {
                        'kind': 'value_outcome_error',
                        'reason': str(error),
                    }
                print(json.dumps(result, ensure_ascii=False), flush=True)
                continue
            if args.free and question.startswith('/choose'):
                command = parse_candidate_command(
                    question,
                    len(getattr(chat, 'last_candidates', [])),
                )
                if command is None:
                    result = {
                        'kind': 'candidate_choice_error',
                        'reason': 'candidate_index_unavailable',
                    }
                else:
                    result = chat.choose_candidate(
                        command['index'],
                        rationale=command['rationale'] or question,
                    )
                print(json.dumps(result, ensure_ascii=False), flush=True)
                continue
            result = (
                chat.free_answer(
                    question,
                    max_new_tokens=args.max_free_tokens,
                    think_mode=args.think_mode,
                    repetition_penalty=args.free_repetition_penalty,
                    no_repeat_ngram_size=args.free_no_repeat_ngram,
                    do_sample=args.free_do_sample,
                    temperature=args.free_temperature,
                    top_p=args.free_top_p,
                    top_k=args.free_top_k,
                    num_beams=args.free_num_beams,
                    include_system=not args.free_no_system,
                    provenance_mode=args.free_provenance_context,
                    candidate_count=args.free_candidate_count,
                    candidate_negative_weight=args.free_candidate_negative_weight,
                )
                if args.free
                else chat.answer(question)
            )
            print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
