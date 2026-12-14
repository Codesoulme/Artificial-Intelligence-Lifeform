"""Local Qwen2.5 chat with an optional migrated SPORA memory sidecar."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
from dataclasses import replace

import torch

from scripts.deepseek_spora_full_stream_loader import load_qwen_streamed
from spora.chat_template_text import render_chat_text
from spora.integrated_checkpoint import load_integrated_runtime
from spora.identity_steering import is_self_expression_question
from spora.qwen_memory_router import (
    is_explicit_memory_query,
    is_personal_memory_query,
    needs_persistent_memory,
)
from spora.qwen_response_budget import (
    CONTINUE_REQUEST,
    CONTINUATION_INSTRUCTION,
    RETRY_FAILED_NOTICE,
    STAGED_NOTICE,
    TARGET_NOTICE,
    continuation_budget,
    continuation_guidance,
    continuation_is_repetitive,
    deduplicate_headings,
    direct_retry_prompt,
    generation_budget,
    generation_plan,
    is_meta_only_answer,
    length_target_reached,
    merge_continuation,
    trim_incomplete,
    visible_character_count,
)
from spora.research_behavior_adapter import conversation_control_answer
from spora.research_revision_state import RevisionState
from spora.source_boundary import source_boundary_answer
from spora.structured_fact_router import (
    best_stored_fact,
    compact_fact,
    fact_relation,
    remember_fact,
    render_fact_answer,
)
from spora.structured_text_memory import (
    StructuredTextMemoryCodec,
    StructuredTextMemoryState,
)
from spora.verified_task_protocol import execute_verified_task
from spora.value_experience import ValueExperienceStore
from spora.value_outcome_command import parse_outcome_command


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE = ROOT / 'runs/open-base-qwen2.5-1.5b-instruct'
DEFAULT_BASE_SHA256 = 'dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee'
DEFAULT_CHECKPOINT = ROOT / 'runs/research/spora-qwen2.5-1.5b-spora-memory-v1/integrated.pt'
DEFAULT_PROFILE = ROOT / 'runs/spora-qwen-profile'
SYSTEM_PROMPT = (
    '你是孢子，一个持续学习的本地中文助手。回答要自然、准确、简洁，先直接解决问题。'
    '不确定或缺少可靠资料时明确说明，不编造书名、作者、日期、地名、数字、法规条款或来源。'
    '用户没有要求长文时，控制在少量段落或必要条目；不要声称拥有未提供的外部观察或实时信息。'
)
FREE_SYSTEM_PROMPT = ''
MAX_HISTORY_TOKENS = 4096


def digest(path):
    result = sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


class QwenSPORAChat:
    def __init__(
        self,
        runtime,
        tokenizer,
        *,
        checkpoint,
        memory_mode='auto',
        max_new_tokens=192,
        answer_mode='free',
        value_store=None,
    ):
        if memory_mode not in {'auto', 'on', 'off'}:
            raise ValueError('memory_mode must be auto, on, or off')
        if answer_mode not in {'free', 'guided'}:
            raise ValueError('answer_mode must be free or guided')
        if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 512:
            raise ValueError('max_new_tokens must be between 1 and 512')
        self.runtime = runtime
        self.tokenizer = tokenizer
        self.checkpoint = Path(checkpoint)
        self.memory_mode = memory_mode
        self.max_new_tokens = max_new_tokens
        self.answer_mode = answer_mode
        self.value_store = value_store
        self.reflection_evidence_policy = 'feedback_only'
        self.last_value_experience_id = None
        self.last_value_reflection = ''
        self.last_value_reflection_packet = None
        self.last_generation_eos = None
        self.staged = None
        self.revision = RevisionState()
        self.history = []

    def reset(self):
        self.revision.reset()
        self.history = []
        self.staged = None
        self.last_value_experience_id = None
        self.last_value_reflection = ''
        self.last_value_reflection_packet = None

    def _system_prompt(self):
        return (
            FREE_SYSTEM_PROMPT
            if getattr(self, 'answer_mode', 'guided') == 'free'
            else SYSTEM_PROMPT
        )

    def _system_messages(self, question):
        content = self._system_prompt()
        store = getattr(self, 'value_store', None)
        if store is not None:
            include_recent = is_self_expression_question(question)
            if hasattr(store, 'reflection_packet'):
                packet = store.reflection_packet(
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
                    store.reflection_context(
                        question,
                        include_recent=True,
                    )
                    if include_recent
                    else store.reflection_context(question)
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
                content = (
                    reflection
                    if not content
                    else content + '\n\n' + reflection
                )
        if not content:
            return []
        return [{'role': 'system', 'content': content}]

    def _observe_value_feedback(self, question):
        store = getattr(self, 'value_store', None)
        experience_id = getattr(self, 'last_value_experience_id', None)
        if store is None or experience_id is None:
            return None
        return store.record_feedback(experience_id, question)

    def record_last_outcome(
        self,
        outcome,
        *,
        text=None,
        source=None,
        score=None,
    ):
        store = getattr(self, 'value_store', None)
        experience_id = getattr(
            self,
            'last_value_experience_id',
            None,
        )
        if store is None:
            raise ValueError('Value experience store is unavailable')
        if experience_id is None:
            raise ValueError('No previous value experience is available')
        return store.record_outcome(
            experience_id,
            outcome,
            text=text,
            source=source,
            score=score,
        )

    def _record_value_experience(self, question, answer):
        store = getattr(self, 'value_store', None)
        if store is None:
            return None
        experience_id = store.record_experience(
            question,
            answer,
            self_state=is_self_expression_question(question),
        )
        self.last_value_experience_id = experience_id
        return experience_id

    def _memory_read(self, question):
        if self.memory_mode == 'on':
            return True
        if self.memory_mode == 'off':
            return False
        return needs_persistent_memory(question)

    def _bounded_history(self, history):
        if not isinstance(history, list):
            raise ValueError('History must be a list')
        selected = []
        used = 0
        for message in reversed(history):
            if not isinstance(message, dict):
                raise ValueError('History messages must be mappings')
            content = message.get('content')
            if not isinstance(content, str):
                raise ValueError('History content must be text')
            token_ids = self.tokenizer.encode(
                content,
                add_special_tokens=False,
            )
            remaining = MAX_HISTORY_TOKENS - used
            if remaining <= 0:
                break
            if len(token_ids) > remaining:
                if selected:
                    break
                token_ids = token_ids[:remaining]
                content = self.tokenizer.decode(
                    token_ids,
                    skip_special_tokens=True,
                )
            selected.append({**message, 'content': content})
            used += len(token_ids)
        return list(reversed(selected))

    def _codec(self):
        structured = self.runtime.state.structured_text
        embedding = self.runtime.decoder.base.model.embed_tokens.weight.detach().cpu()
        if structured is None:
            return StructuredTextMemoryCodec(
                embedding,
                memory_width=self.runtime.organism.config.memory_width,
                identity_slots=5,
                fact_slots=5,
                identity_slot_width=9,
                fact_slot_width=9,
                seed=29071,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        return StructuredTextMemoryCodec.from_config(
            embedding,
            structured.codec_config,
        )

    @torch.no_grad()
    def remember(self, fact):
        codec = self._codec()
        compact = compact_fact(fact)
        identity_ids = self.tokenizer.encode(
            compact['memory_key'].replace(':', ''),
            add_special_tokens=False,
        )
        fact_ids = self.tokenizer.encode(
            compact['value_text'],
            add_special_tokens=False,
        )
        packet, metadata = codec.encode(identity_ids, fact_ids)
        structured = self.runtime.state.structured_text
        if structured is None:
            structured = StructuredTextMemoryState(codec.config_dict())
        elif structured.codec_config != codec.config_dict():
            raise ValueError('Structured memory codec configuration changed')
        updated = structured.put_relation(
            0,
            fact_relation(compact['memory_key']),
            packet,
            metadata,
            self.runtime.organism.config.memory_width,
            self.runtime.organism.config.key_count,
            replace_existing=True,
            retain_previous=True,
        )
        self.runtime.state = replace(self.runtime.state, structured_text=updated)
        self.runtime.save(self.checkpoint)
        return updated.revision

    @torch.no_grad()
    def recall(self, question):
        structured = self.runtime.state.structured_text
        if structured is None:
            return None
        match = best_stored_fact(question, structured.relations)
        if match is None:
            return None
        codec = self._codec()
        record = structured.records[match['slot']]
        decoded = codec.decode(record.packet, record.metadata)
        fact = self.tokenizer.decode(
            decoded['fact']['token_ids'],
            skip_special_tokens=True,
        ).strip()
        memory_key = match['memory_key']
        if not fact:
            return None
        return {
            'fact': render_fact_answer(memory_key, fact),
            'score': match['score'],
            'revision': record.revision,
        }

    def _generate(
        self,
        question,
        memory_read,
        *,
        continuation=False,
        original_question=None,
        history=None,
        limit_override=None,
        continuation_instruction=None,
    ):
        context = self._bounded_history(
            self.history if history is None else history
        )
        if continuation:
            messages = [
                *self._system_messages(original_question or question),
                *context,
                {
                    'role': 'user',
                    'content': (
                        continuation_instruction
                        or CONTINUATION_INSTRUCTION
                    ),
                },
            ]
            limit = generation_budget(
                original_question or question,
                self.max_new_tokens,
            )
        else:
            messages = [
                *self._system_messages(question),
                *context,
                {'role': 'user', 'content': question},
            ]
            limit = generation_budget(question, self.max_new_tokens)
        if limit_override is not None:
            if type(limit_override) is not int or not 1 <= limit_override <= 512:
                raise ValueError('Generation override must be between 1 and 512')
            limit = limit_override
        text = render_chat_text(self.tokenizer, messages)
        inputs = self.tokenizer(text, return_tensors='pt').to('cuda')
        options = {
            'max_new_tokens': limit,
            'do_sample': False,
            'pad_token_id': self.tokenizer.eos_token_id,
            'eos_token_id': self.tokenizer.eos_token_id,
        }
        if getattr(self, 'answer_mode', 'guided') == 'guided':
            options.update({
                'repetition_penalty': 1.05,
                'no_repeat_ngram_size': 4,
            })
        with torch.inference_mode():
            if memory_read:
                output = self.runtime.generate(
                    **inputs,
                    memory_read_mask=torch.tensor([True], device='cuda'),
                    **options,
                )
            else:
                output = self.runtime.decoder.generate(**inputs, **options)
        generated = output[0, inputs.input_ids.shape[1]:]
        self.last_generation_eos = bool(
            generated.numel()
            and int(generated[-1]) == self.tokenizer.eos_token_id
        )
        answer = self.tokenizer.decode(
            generated,
            skip_special_tokens=True,
        ).strip()
        return {
            'answer': answer,
            'eos': self.last_generation_eos,
            'limit': limit,
        }

    def _generate_complete(
        self,
        question,
        memory_read,
        *,
        continuation=False,
        original_question=None,
        existing_answer='',
    ):
        guided = getattr(self, 'answer_mode', 'guided') == 'guided'
        plan_question = original_question or question
        plan = generation_plan(
            plan_question,
            self.max_new_tokens,
            history=self.history,
        )
        generated = self._generate(
            question,
            memory_read,
            continuation=continuation,
            original_question=original_question,
            limit_override=plan.initial_tokens,
        )
        initial_limit = generated['limit']
        used_limit = generated['limit']
        cleaned = (
            trim_incomplete(generated['answer'])
            if guided
            else generated['answer'].strip()
        )
        answer = (
            merge_continuation(existing_answer, cleaned)
            if existing_answer
            else cleaned
        )
        if guided:
            answer = deduplicate_headings(answer)
        complete = generated['eos']
        target_reached = length_target_reached(
            answer,
            plan.target_characters,
        )
        segments = 1
        retry_count = 0
        repetition_guard_count = 0
        quality_failure = False
        if guided and continuation_is_repetitive(existing_answer, cleaned):
            quality_failure = True
            repetition_guard_count += 1
        elif guided and is_meta_only_answer(answer):
            quality_failure = True
        if quality_failure:
            retry_limit = continuation_budget(
                initial_limit,
                used_limit,
                plan.total_tokens,
            )
            if retry_limit > 0:
                answer = existing_answer if existing_answer else ''
                retry_generated = self._generate(
                    direct_retry_prompt(plan_question),
                    False,
                    history=self.history,
                    limit_override=retry_limit,
                )
                used_limit += retry_generated['limit']
                segments += 1
                retry_count = 1
                retry_clean = trim_incomplete(retry_generated['answer'])
                retry_bad = (
                    not retry_clean
                    or is_meta_only_answer(retry_clean)
                    or continuation_is_repetitive(
                        existing_answer,
                        retry_clean,
                    )
                )
                if not retry_bad:
                    quality_failure = False
                    answer = (
                        merge_continuation(existing_answer, retry_clean)
                        if existing_answer
                        else retry_clean
                    )
                complete = (
                    False
                    if retry_bad
                    else retry_generated['eos']
                )
                target_reached = length_target_reached(
                    answer,
                    plan.target_characters,
                )
            else:
                answer = existing_answer if existing_answer else ''
                complete = False
        while (
            (
                complete is False
                or (guided and target_reached is False)
            )
            and answer.strip()
            and quality_failure is False
            and getattr(self, 'allow_auto_continuation', True)
        ):
            next_limit = continuation_budget(
                initial_limit,
                used_limit,
                plan.total_tokens,
            )
            if next_limit == 0:
                break
            previous_answer = answer
            next_history = [
                *self.history,
                {'role': 'user', 'content': question},
                {'role': 'assistant', 'content': answer},
            ]
            instruction = (
                continuation_guidance(
                    answer,
                    plan.target_characters if target_reached is False else None,
                )
                if guided
                else '接着上一条回答继续。'
            )
            generated = self._generate(
                '继续',
                False,
                continuation=True,
                original_question=original_question or question,
                history=next_history,
                limit_override=next_limit,
                continuation_instruction=instruction,
            )
            used_limit += generated['limit']
            segments += 1
            cleaned = (
                trim_incomplete(generated['answer'])
                if guided
                else generated['answer'].strip()
            )
            if not cleaned.strip():
                break
            if guided and is_meta_only_answer(cleaned):
                complete = generated['eos']
                break
            if guided and continuation_is_repetitive(answer, cleaned):
                repetition_guard_count += 1
                complete = False
                break
            answer = merge_continuation(answer, cleaned)
            if guided:
                answer = deduplicate_headings(answer)
            complete = generated['eos']
            target_reached = length_target_reached(
                answer,
                plan.target_characters,
            )
            if answer == previous_answer:
                break
        if guided and not answer.strip():
            quality_failure = True
        if (
            guided
            and
            not answer.strip()
            and (
                plan.target_characters is not None
                or quality_failure
            )
        ):
            answer = RETRY_FAILED_NOTICE
        if guided:
            answer = deduplicate_headings(answer)
        return {
            'answer': answer,
            'eos': complete,
            'limit': used_limit,
            'initial_limit': initial_limit,
            'total_limit': plan.total_tokens,
            'requested_characters': plan.requested_characters,
            'target_characters': plan.target_characters,
            'target_reached': target_reached,
            'visible_characters': visible_character_count(answer),
            'expected_segments': plan.expected_segments,
            'segments': segments,
            'retry_count': retry_count,
            'repetition_guard_count': repetition_guard_count,
            'quality_failure': quality_failure,
        }

    @torch.inference_mode()
    def turn(self, question):
        if not isinstance(question, str) or not question.strip():
            raise ValueError('消息不能为空')
        if len(question) > 512:
            raise ValueError('每条消息最多 512 个字符。')
        self.last_value_reflection = ''
        self._observe_value_feedback(question)
        if self.staged is not None and CONTINUE_REQUEST.fullmatch(question):
            previous = self.staged
            generated = self._generate_complete(
                question,
                False,
                continuation=True,
                original_question=previous['question'],
                existing_answer=previous['answer'],
            )
            merged = generated['answer']
            addition = merged[len(previous['answer']):].strip()
            segment = addition
            if generated['eos'] and generated['target_reached']:
                self.staged = None
                staged = False
                history_answer = segment
                answer = segment
            else:
                self.staged = {
                    'question': previous['question'],
                    'answer': merged,
                }
                staged = True
                history_answer = segment
                answer = (
                    segment
                    + (
                        TARGET_NOTICE
                        if generated['target_reached'] is False
                        else STAGED_NOTICE
                    )
                    if getattr(self, 'answer_mode', 'guided') == 'guided'
                    else segment
                )
            self.history.extend([
                {'role': 'user', 'content': question},
                {'role': 'assistant', 'content': history_answer},
            ])
            self.history = self.history[-8:]
            value_experience_id = self._record_value_experience(
                question,
                answer,
            )
            return {
                'kind': 'chat',
                'answer': answer,
                'full_answer': merged,
                'source': 'qwen_continuation',
                'memory_read': False,
                'generation_eos': generated['eos'],
                'generation_limit': generated['limit'],
                'generation_segments': generated['segments'],
                'generation_total_limit': generated['total_limit'],
                'generation_expected_segments': generated['expected_segments'],
                'generation_requested_characters': generated[
                    'requested_characters'
                ],
                'generation_target_characters': generated[
                    'target_characters'
                ],
                'generation_target_reached': generated['target_reached'],
                'generation_visible_characters': generated[
                    'visible_characters'
                ],
                'generation_retry_count': generated['retry_count'],
                'generation_repetition_guard_count': generated[
                    'repetition_guard_count'
                ],
                'generation_quality_failure': generated['quality_failure'],
                'value_experience_id': value_experience_id,
                'staged': staged,
            }
        remembered = remember_fact(question)
        if remembered is not None and self.memory_mode != 'off':
            revision = self.remember(remembered)
            value_experience_id = self._record_value_experience(
                question,
                '记住了。',
            )
            return {
                'kind': 'memory',
                'answer': '记住了。',
                'source': 'structured_memory_write',
                'memory_read': False,
                'memory_revision': revision,
                'value_experience_id': value_experience_id,
            }
        if (
            self.memory_mode != 'off'
            and is_personal_memory_query(question)
        ):
            recalled = self.recall(question)
            if recalled is not None:
                answer = recalled['fact']
                source = 'structured_memory'
            elif is_explicit_memory_query(question):
                answer = '没有可核对的个人记录，无法确认。'
                source = 'memory_boundary'
            else:
                recalled = None
            if recalled is not None or is_explicit_memory_query(question):
                self.history.extend([
                    {'role': 'user', 'content': question},
                    {'role': 'assistant', 'content': answer},
                ])
                self.history = self.history[-8:]
                value_experience_id = self._record_value_experience(
                    question,
                    answer,
                )
                return {
                    'kind': 'chat',
                    'answer': answer,
                    'source': source,
                    'memory_read': True,
                    'value_experience_id': value_experience_id,
                }
        guided = getattr(self, 'answer_mode', 'guided') == 'guided'
        self.revision.observe(question)
        controlled = (
            self.revision.answer(question)
            if guided
            else None
        )
        if controlled is not None:
            answer = controlled
            source = 'revision_state'
            memory_read = False
            verified = None
        else:
            answer = (
                conversation_control_answer(question, self.history)
                if guided
                else None
            )
            source = 'conversation_control'
            memory_read = False
            verified = None
            generation_eos = None
            generation_limit = None
            generation_segments = None
            generation_total_limit = None
            generation_expected_segments = None
            generation_requested_characters = None
            generation_target_characters = None
            generation_target_reached = True
            generation_visible_characters = None
            generation_retry_count = 0
            generation_repetition_guard_count = 0
            generation_quality_failure = False
            if answer is None:
                boundary = (
                    source_boundary_answer(question)
                    if guided
                    else None
                )
                if boundary is not None:
                    answer = boundary
                    source = 'source_boundary'
                else:
                    verified = (
                        execute_verified_task(question)
                        if guided
                        else None
                    )
                    if verified is not None:
                        answer = verified.answer
                        source = 'verified_task'
                    else:
                        memory_read = self._memory_read(question)
                        if memory_read:
                            recalled = self.recall(question)
                            if recalled is not None:
                                answer = recalled['fact']
                                source = 'structured_memory'
                            elif is_explicit_memory_query(question):
                                answer = '没有可核对的个人记录，无法确认。'
                                source = 'memory_boundary'
                            else:
                                generated = self._generate_complete(question, False)
                                answer = generated['answer']
                                generation_eos = generated['eos']
                                generation_limit = generated['limit']
                                generation_segments = generated['segments']
                                generation_total_limit = generated[
                                    'total_limit'
                                ]
                                generation_expected_segments = generated[
                                    'expected_segments'
                                ]
                                generation_requested_characters = generated[
                                    'requested_characters'
                                ]
                                generation_target_characters = generated[
                                    'target_characters'
                                ]
                                generation_target_reached = generated[
                                    'target_reached'
                                ]
                                generation_visible_characters = generated[
                                    'visible_characters'
                                ]
                                generation_retry_count = generated[
                                    'retry_count'
                                ]
                                generation_repetition_guard_count = generated[
                                    'repetition_guard_count'
                                ]
                                generation_quality_failure = generated[
                                    'quality_failure'
                                ]
                                source = 'qwen'
                        else:
                            generated = self._generate_complete(question, False)
                            answer = generated['answer']
                            generation_eos = generated['eos']
                            generation_limit = generated['limit']
                            generation_segments = generated['segments']
                            generation_total_limit = generated['total_limit']
                            generation_expected_segments = generated[
                                'expected_segments'
                            ]
                            generation_requested_characters = generated[
                                'requested_characters'
                            ]
                            generation_target_characters = generated[
                                'target_characters'
                            ]
                            generation_target_reached = generated[
                                'target_reached'
                            ]
                            generation_visible_characters = generated[
                                'visible_characters'
                            ]
                            generation_retry_count = generated['retry_count']
                            generation_repetition_guard_count = generated[
                                'repetition_guard_count'
                            ]
                            generation_quality_failure = generated[
                                'quality_failure'
                            ]
                            source = 'qwen'
        staged = False
        history_answer = answer
        if source == 'qwen' and (
            generation_eos is False
            or generation_target_reached is False
        ):
            clean = (
                trim_incomplete(answer)
                if guided
                else answer.strip()
            )
            self.staged = {
                'question': question,
                'answer': clean,
            }
            answer = (
                clean
                + (
                    TARGET_NOTICE
                    if generation_target_reached is False
                    else STAGED_NOTICE
                )
                if guided
                else clean
            )
            history_answer = clean
            staged = True
        elif source == 'qwen':
            self.staged = None
        self.history.extend([
            {'role': 'user', 'content': question},
            {'role': 'assistant', 'content': history_answer},
        ])
        self.history = self.history[-8:]
        value_experience_id = self._record_value_experience(
            question,
            answer,
        )
        reflection_packet = getattr(
            self,
            'last_value_reflection_packet',
            None,
        )
        result = {
            'kind': 'chat',
            'answer': answer,
            'source': source,
            'memory_read': memory_read,
            'staged': staged,
            'value_experience_id': value_experience_id,
            'value_reflection_used': bool(self.last_value_reflection),
            'value_reflection_packet': reflection_packet,
            'value_reflection_experience_ids': [
                record['experience_id']
                for record in (
                    reflection_packet or {}
                ).get('records', [])
            ],
        }
        if source == 'qwen':
            result['generation_eos'] = self.last_generation_eos
            result['generation_limit'] = generation_limit
            result['generation_segments'] = generation_segments
            result['generation_total_limit'] = generation_total_limit
            result['generation_expected_segments'] = (
                generation_expected_segments
            )
            result['generation_requested_characters'] = (
                generation_requested_characters
            )
            result['generation_target_characters'] = (
                generation_target_characters
            )
            result['generation_target_reached'] = generation_target_reached
            result['generation_visible_characters'] = (
                generation_visible_characters
            )
            result['generation_retry_count'] = generation_retry_count
            result['generation_repetition_guard_count'] = (
                generation_repetition_guard_count
            )
            result['generation_quality_failure'] = (
                generation_quality_failure
            )
        if verified is not None:
            result['verified_task'] = verified.as_dict()
        return result


def load_chat(args):
    if digest(args.base_dir / 'model.safetensors') != args.base_sha256:
        raise ValueError('Qwen base digest mismatch')
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        args.base_dir,
        local_files_only=True,
        trust_remote_code=False,
    )
    base = load_qwen_streamed(
        args.base_dir,
        args.base_sha256,
        stage_output_projection=True,
    )
    runtime = load_integrated_runtime(
        args.profile / 'integrated.pt',
        base,
        args.base_dir,
        disposable_base=True,
    )
    runtime.decoder.eval().requires_grad_(False)
    base.lm_head.to(base.device)
    value_store = ValueExperienceStore(
        args.profile / 'value-experience.jsonl'
    )
    return QwenSPORAChat(
        runtime,
        tokenizer,
        checkpoint=args.profile / 'integrated.pt',
        memory_mode=args.memory_mode,
        max_new_tokens=args.max_new_tokens,
        answer_mode=args.answer_mode,
        value_store=value_store,
    )


def prepare_profile(source, profile):
    source = Path(source)
    profile = Path(profile)
    profile.mkdir(parents=True, exist_ok=True)
    destination = profile / 'integrated.pt'
    if not destination.exists():
        shutil.copy2(source, destination)
    manifest = {
        'format': 'spora-qwen-profile-v1',
        'source_checkpoint': str(source),
        'source_sha256': digest(source),
        'working_checkpoint': str(destination),
    }
    (profile / 'profile.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    return destination


def lines(interactive):
    while True:
        try:
            yield input('你> ' if interactive else '')
        except (EOFError, KeyboardInterrupt):
            return


def main(args):
    interactive = sys.stdin.isatty() and not args.json
    if interactive:
        print('正在加载 Qwen2.5 与孢子记忆，首次打开约需一分钟。', flush=True)
    chat = load_chat(args)
    if interactive:
        print('孢子 Qwen 记忆版已就绪。输入 /清空对话 或 /退出。', flush=True)
    for raw in lines(interactive):
        line = raw.strip()
        if not line:
            continue
        if line == '/退出':
            break
        if line == '/清空对话':
            chat.reset()
            result = {'kind': 'reset', 'answer': '已清空本轮对话，持久记忆保留。'}
        elif line.startswith('/outcome'):
            try:
                command = parse_outcome_command(line)
                if command is None:
                    raise ValueError('Invalid outcome command')
                event = chat.record_last_outcome(**command)
                result = {
                    'kind': 'value_outcome',
                    'answer': '已记录这次回答的结果。',
                    'event': event,
                }
            except ValueError as error:
                result = {
                    'kind': 'value_outcome_error',
                    'reason': str(error),
                }
        else:
            try:
                result = chat.turn(line)
            except (OSError, RuntimeError, ValueError) as error:
                result = {'kind': 'error', 'answer': str(error)}
        if args.json:
            print(json.dumps(result, ensure_ascii=False), flush=True)
        else:
            print(f"孢子> {result['answer']}", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-dir', type=Path, default=DEFAULT_BASE)
    parser.add_argument('--base-sha256', default=DEFAULT_BASE_SHA256)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--profile', type=Path, default=DEFAULT_PROFILE)
    parser.add_argument('--memory-mode', choices=('auto', 'on', 'off'), default='auto')
    parser.add_argument('--max-new-tokens', type=int, default=192)
    parser.add_argument(
        '--answer-mode',
        choices=('free', 'guided'),
        default='free',
    )
    parser.add_argument('--json', action='store_true')
    options = parser.parse_args()
    prepare_profile(options.checkpoint, options.profile)
    main(options)
