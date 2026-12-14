"""Interactive DeepSeek chat with a dedicated, versioned SPORA memory profile."""

import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
import sys
from types import SimpleNamespace
from uuid import uuid4

import torch
from torch.nn import functional as F

from scripts.audit_spora_active_time import TIME
from scripts.audit_spora_dialogue_version_scope import TemporalProposals
from scripts.audit_spora_dialogue_working_state import FrozenTurnFeatures
from scripts.audit_spora_dual_version_reply import FIELDS, reply as version_reply
from scripts.audit_spora_dual_version_routing import reply_to_route
from scripts.audit_spora_fast_weight_lexical_write import SOURCE, base, compress_dimension, tokens
from scripts.audit_spora_typed_composition import SLOTS, arrangement
from scripts.audit_spora_version_coverage import write_fresh
from scripts.audit_spora_versioned_memory_generation import read_versions
from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from scripts.spora_rating_choice_commands import HELP as RATING_HELP, RatingChoiceCommands
from scripts.deepseek_spora_ttt_read_adapter_pilot import generate
from spora.awake_chat import awake_chat_lines
from spora.generative_ui_protocol import (
    GenerativeUIError,
    extract_generative_ui,
    parse_generative_ui,
    ui_model_instructions,
)
from spora.generative_ui_terminal import render_terminal_ui, sanitize_terminal_text
from spora.integrated_checkpoint import load_integrated_runtime
from spora.model_recovery import verify_recovery_bundle
from spora.research_learned_revision_state import LearnedRevisionState
from spora.state_response_runtime import guarded_state_answer
from spora.state_template_router import StateTemplateRouter
from spora.research_constraint_guard import guard_constraint_response
from spora.research_behavior_adapter import (
    behavior_answer_for_question, behavior_generation_history,
    behavior_followup_answer, behavior_generation_options,
    behavior_retains_dialogue, conversation_control_answer, load_residual_delta,
    routed_behavior_category, using_behavior_residual,
)
from spora.research_behavior_router import BehaviorRouter
from spora.research_multi_version_route import resolve_address
from spora.research_rating_choice_store import RatingChoiceStore
from spora.research_revision_state import RevisionState
from spora.verified_task_protocol import execute_verified_task
from spora.pretrained_attention import SPORAResidualBlock
from spora.research_recurrent_decode import load_recurrent_replacements
from spora.research_ttt_ntp import LowRankFastWeight
from spora.research_version_dialogue_scope import (PartialLookup, advance_scope, ambiguous_partial_reply, archive_lookup_canceled,
                                                   continue_lookup_pair, continue_partial_lookup, dialogue_targets,
                                                   eligible_spoken_lookup, pending_after_lookup, pending_followup_targets,
                                                   pending_pair_after_lookup, resolve_spoken_proposal, start_partial_lookup)
from spora.research_version_store import MemoryAddress, VersionStore
from spora.research_version_timeline import parse_version_query
from spora.research_versioned_memory_pointer import VersionReplyActions


FIELD_IDS = {label: field for field, label in FIELDS.items()}
NAME = re.compile(r'[\u3400-\u9fff]{2,12}')
VALUE = re.compile(r'[\w ·-]{1,24}')
CANCEL = re.compile(r'^(?:先别查(?:了)?|先不查(?:了)?|不查了|算了|先暂停)(?:[，,。；;！!\s]|$)')
STANDALONE_LOOKUP_CANCEL = re.compile(
    r'(?:本次|本轮|这次|这轮)(?:调档|调阅|查阅|查询)'
    r'(?:到此为止|就此结束|(?:无须|无需|不用)(?:再|接着|继续)?(?:办|查|处理))'
    r'[。！!]*'
)
SWITCH_LOOKUP = re.compile(r'^(?:那就|那|请|还是|现在)?(?:改查|换查)\s*(?P<target>.+)$')
SWITCH_ALTERNATIVE = re.compile(r'还是|或者|抑或|或是|以及|两(?:项|条)')
DEFER_UNTIL = re.compile(r'(?:稍后|过会儿|等会儿|改天|下次)再(?:问|查|说)[。！？!?]*$')
HELP = ('/记 姓名 | 字段 | 短值 [| 生效日期 YYYY-MM-DD]。字段可用饮品、见面地点、用品、书目。'
        '查询时可说「请查林语的饮品当前版」，再问「那上一版呢」。'
        '/清空对话 清除本轮对话和指代范围。/退出 结束。')
COMPOSE_HELP = ('/成句 姓名 | 字段版次 | 字段版次 | 时间 | 写作要求。'
                '也可先查两项后说「按这两项写一句消息」。'
                '可组合见面地点和用品、见面地点和书目、书目和饮品。')
COMPOSE_PAIRS = (
    {'places', 'items'}, {'places', 'books'}, {'books', 'drinks'},
)
COMPOSE_FIELD = re.compile(r'(饮品|见面地点|用品|书目)\s*(当前版|首版|上一版|第[一二三四五六七八九1-9]版)')
COMPOSE_REFERENCE = re.compile(r'^(?:那就|那|接着|麻烦|请|就)?(?:按|用|根据)(?:刚(?:刚)?查到的)?这两(?:条记录|项记录|条|项)')
COMPOSE_ACTION = re.compile(r'(?:写|拟)(?:出|好|成)?(?:一条|一句|个|条|句)?(?:微信|短讯|短信|便条|通知|消息|提醒|邀约)')
COMPOSE_CANCEL = re.compile(r'先别|不用写|不要写|还没定|还未确定|待定|取消|算了|换(?:个|一个)?(?:话题|问题)|改查')
CONFIRMED_TIME = re.compile(r'(?:时间(?:是|定(?:在|为)|改(?:到|成))|(?:就)?约在)\s*(' + TIME.pattern + r')(?=[，,。！？!?；;\s]|$)')
BARE_TIME = re.compile(r'(?:时间(?:是|定(?:在|为)|改(?:到|成))\s*)?(' + TIME.pattern + r')[。！？!?]?')
AWAKE_RECALL = re.compile(
    r'(?:请)?(?:再说一遍刚才查到的(?:那项|记录)?|把刚才查到的(?:那项|记录)?再说一遍'
    r'|刚才查到的(?:那项|记录)?是什么)[。！？!?]?'
)
AWAKE_HELP = '/status 查看持续状态，/relax 放松，/focus 专注，/sleep 暂停，/wake 唤醒。'


def configure_stdio_utf8():
    """Keep piped Chinese prompts and JSON replies lossless on Windows."""
    for stream, errors in ((sys.stdin, 'strict'), (sys.stdout, 'replace'), (sys.stderr, 'replace')):
        reconfigure = getattr(stream, 'reconfigure', None)
        if reconfigure is not None:
            reconfigure(encoding='utf-8', errors=errors)


def write_request(raw, today):
    parts = [part.strip() for part in raw.split('|')]
    if len(parts) not in (3, 4):
        raise ValueError('请用 /记 姓名 | 字段 | 短值 [| YYYY-MM-DD]。')
    name, field, value = parts[:3]
    if not NAME.fullmatch(name):
        raise ValueError('姓名须为 2 到 12 个中文字符。同名记录可使用不同显示名。')
    if field not in FIELD_IDS:
        raise ValueError('字段请选择饮品、见面地点、用品或书目。')
    if not VALUE.fullmatch(value):
        raise ValueError('请用简短的名称或数值，可含空格、间隔号和连字符。')
    try:
        effective = date.fromisoformat(parts[3]) if len(parts) == 4 else today
        if len(parts) == 4 and effective.isoformat() != parts[3]:
            raise ValueError('Noncanonical date')
    except ValueError as error:
        raise ValueError('日期请用 YYYY-MM-DD。') from error
    return MemoryAddress(name, FIELD_IDS[field]), value, effective


def compose_request(raw):
    parts = [part.strip() for part in raw.split('|', 4)]
    if len(parts) != 5 or not all(parts) or not NAME.fullmatch(parts[0]):
        raise ValueError(COMPOSE_HELP)
    name, first, second, when, question = parts
    targets = []
    for field in (first, second):
        match = COMPOSE_FIELD.fullmatch(field)
        if not match:
            raise ValueError('请明确写出每个字段的版次，例如「见面地点当前版」。')
        label, version = match.groups()
        targets.append((MemoryAddress(name, FIELD_IDS[label]), parse_version_query(version)))
    if {address.field for address, _ in targets} not in COMPOSE_PAIRS:
        raise ValueError(COMPOSE_HELP)
    if not VALUE.fullmatch(when) or len(question) > 512:
        raise ValueError('请给出一个简短的明确时间及不超过 512 字的写作要求。')
    return targets, when, question


def compose_followup(question):
    return bool(COMPOSE_REFERENCE.match(question) and COMPOSE_ACTION.search(question)
                and not COMPOSE_CANCEL.search(question) and not re.search(r'[“”「」]|翻译|润色', question))


def confirmed_time(question, *, answer_only=False):
    if COMPOSE_CANCEL.search(question) or re.search(r'或者|还是|暂定|如果|可能|不确定|未定|备选|[“”「」]', question):
        return None
    if answer_only:
        match = BARE_TIME.fullmatch(question)
        return match[1] if match else None
    choices = CONFIRMED_TIME.findall(question)
    candidates = [match.group() for match in TIME.finditer(question)]
    return choices[0] if len(choices) == 1 and candidates == choices else None


def clarify(catalog, targets, reasons, today):
    duplicate = len({item.address for item in targets if item.address}) < sum(item.address is not None for item in targets)
    if len(targets) > 2 or (duplicate and 'located' in reasons):
        return '请分开查阅，每次明确指定一项或两项记录。'
    for item, reason in zip(targets, reasons, strict=True):
        address = item.address
        if address is None:
            return '我还没确定要查谁的哪项记录。请告诉我姓名和事项。'
        label = FIELDS[address.field]
        if reason == 'unknown_address' or address not in catalog:
            return f'我没有找到{address.name}的{label}记录。请核对姓名或事项。'
        if reason == 'missing_version':
            return f'{address.name}的{label}找不到这一版。你可以指定当前版或首版。'
        if reason == 'unresolved_scope':
            active = [entry for entry in catalog[address] if entry.effective <= today and entry.observed <= today]
            if not active:
                return f'{address.name}的{label}目前没有生效的记录。'
            if len(active) == 1:
                return f'{address.name}的{label}目前只有一版。你可以说「查当前版」。'
            return f'{address.name}的{label}要查当前版、首版，还是上一版？'
    return '请分别给出要查的人物、事项和版次。'


def deferred_lookup(question):
    if STANDALONE_LOOKUP_CANCEL.fullmatch(question.strip()):
        return True
    canceled = CANCEL.match(question)
    if not canceled:
        return False
    remainder = question[canceled.end():].strip('，,。；;！! ')
    return not remainder or bool(DEFER_UNTIL.search(remainder))


def ask_lookup_coordinate(partial):
    if partial.owner is None and partial.field is not None:
        return f'请告诉我要查谁的{FIELDS[partial.field]}。'
    if partial.owner is None:
        return '请告诉我要查谁的哪项记录。'
    if partial.field is None:
        return f'要查{partial.owner}的哪项记录？可回答饮品、见面地点、用品或书目。'
    return f'要查{partial.owner}的{FIELDS[partial.field]}哪一版？可回答当前版、首版或上一版。'


def ask_spoken_approval(address):
    return {'kind': 'clarify', 'answer': (f'你是要查{address.name}的{FIELDS[address.field]}吗？'
                                          '确认后可以说「是，上一版」或「是」，也可直接改口。'),
            'selected': [], 'reasons': ['unconfirmed_address']}


def format_terminal_result(result, *, generative_ui=False, on_rendered=None,
                           on_failed=None):
    answer = str(result.get('answer', ''))
    if not generative_ui or result.get('presentation') is None:
        return answer
    try:
        spec = parse_generative_ui(result['presentation'])
        rendered = render_terminal_ui(spec)
    except (GenerativeUIError, OSError) as error:
        if on_failed is not None and 'spec' in locals():
            try:
                on_failed(spec, result, error)
            except (OSError, ValueError, sqlite3.Error):
                pass
        detail = sanitize_terminal_text(error)
        return f'{answer}\n\n界面未通过验证：{detail}'.strip()
    if on_rendered is not None:
        on_rendered(spec, result)
    return '\n\n'.join(part for part in (answer.strip(), rendered) if part)


class VersionChat:
    def __init__(self, store, model, tokenizer, reader, propose, settings, *, ordinary_tokens, composer=None,
                 typed_lookup=False, awake=None, spoken=None, rating_choices=None,
                 typed_revision_state=False, revision_state=None,
                 behavior_blocks=None, behavior_delta=None, behavior_overrides=None,
                 behavior_router=None, generative_ui=False,
                 state_template_router=None):
        self.store, self.model, self.tokenizer, self.reader = store, model, tokenizer, reader
        self.propose, self.settings, self.ordinary_tokens = propose, settings, ordinary_tokens
        self.composer = composer
        self.typed_lookup = typed_lookup
        self.awake = awake
        self.spoken = spoken
        self.rating_choices = rating_choices
        self.typed_revision_state = typed_revision_state
        self.external_revision_state = revision_state
        self.behavior_blocks = behavior_blocks or {}
        self.behavior_delta = behavior_delta
        self.behavior_overrides = behavior_overrides or {}
        self.behavior_router = behavior_router
        self.generative_ui = generative_ui
        self.state_template_router = state_template_router
        self.behavior_followup = None
        self.behavior_embedding = model.get_input_embeddings().weight.detach()
        embedding = model.get_input_embeddings().weight.detach()
        self.columns = compress_dimension(embedding.shape[1]).to(embedding.device)
        self.codebook = F.normalize(embedding.index_select(1, self.columns).float(), dim=-1)
        self.reset_dialogue(reset_revision=False)

    def guard_constraint_answer(self, answer):
        if self.revision_state is None:
            return answer
        state = (
            self.revision_state.state
            if getattr(self.revision_state, 'state', None) is not None
            else self.revision_state
        )
        if not state.constraint_active:
            return answer
        return guard_constraint_response(answer, state.constraint_state())

    def consume_constraint_exception(self):
        if self.revision_state is None:
            return False
        consumer = getattr(self.revision_state, 'consume_constraint_exceptions', None)
        if consumer is not None:
            return consumer()
        state = getattr(self.revision_state, 'state', self.revision_state)
        return state.consume_constraint_exceptions()

    def reset_dialogue(self, *, keep_rating_context=False, reset_revision=True):
        if self.rating_choices is not None and not keep_rating_context:
            self.rating_choices.reset()
        if self.awake is not None:
            self.awake[1]()
        self.history, self.scope, self.pending = [], (), None
        self.pending_pair = ()
        self.partial_lookup = None
        self.spoken_pending = None
        self.compose_selection, self.compose_pending = (), None
        self.behavior_followup = None
        if self.external_revision_state is not None:
            if reset_revision:
                self.external_revision_state.reset()
            self.revision_state = self.external_revision_state
        else:
            self.revision_state = RevisionState() if self.typed_revision_state else None

    @torch.inference_mode()
    def save(self, raw, today):
        address, value, effective = write_request(raw, today)
        pieces = tokens(self.tokenizer, value)
        if not 1 <= len(pieces) <= 4 or set(pieces) & set(self.tokenizer.all_special_ids):
            raise ValueError('这个值太长，请用四个分词以内的短名称。')
        bank = write_fresh(self.model, self.tokenizer, self.columns, layer=self.settings['layers'][0],
                           eta=self.settings['eta'], ridge=self.settings['ridge'],
                           events={address.field: ((address.name, value),)},
                           facts={address.field: '\n{value}'}, minimum_tokens=1)
        if read_versions(bank, self.codebook)[address.name][0].tolist() != pieces:
            raise ValueError('写入前的读回校验未通过，请换一个短名称。')
        keys, values = bank[address.name][0]
        number = self.store.append(uuid4().hex, address, effective, today, LowRankFastWeight(keys, values))
        self.reset_dialogue()
        return {'kind': 'saved', 'answer': f'已登记{address.name}的{FIELDS[address.field]}。', 'record': number}

    @torch.inference_mode()
    def compose(self, raw, today):
        if self.composer is None:
            raise ValueError('启动时请用 --composition 指定成句模型目录。')
        if self.awake is not None:
            self.awake[1]()
        self.scope, self.pending = (), None
        self.pending_pair = ()
        self.partial_lookup = None
        self.spoken_pending = None
        self.compose_selection, self.compose_pending = (), None
        targets, when, question = compose_request(raw)
        catalog = self.store.catalog()
        decisions = [resolve_address(catalog, address, query, today, retain_same_day=True)
                     for address, query in targets]
        if any(reason != 'located' for _, reason in decisions):
            answer = next(f'未找到{address.name}的{FIELDS[address.field]}的指定版次。'
                          for (address, _), (_, reason) in zip(targets, decisions, strict=True)
                          if reason != 'located')
            return {'kind': 'clarify', 'answer': answer, 'selected': []}
        return self.compose_selected(question, when, tuple(
            (address, number) for (address, _), (number, _) in zip(targets, decisions, strict=True)
        ))

    def compose_selected(self, question, when, selection):
        if when not in question:
            question += f'时间是{when}。'
        when_ids = tokens(self.tokenizer, when)
        if not 1 <= len(when_ids) <= 4 or self.tokenizer.decode(when_ids) != when:
            raise ValueError('时间须能按原文编码为一至四个词元。')
        selected = [number for _, number in selection]
        bank = {}
        for number in selected:
            state = self.store.read(number)
            bank[number] = [(state.keys, state.values)]
        values = read_versions(bank, self.codebook)
        fields = [(address.field, values[number][0]) for address, number in selection]
        memory = arrangement([*fields, ('time', torch.tensor(when_ids, device=self.model.device))])
        output = version_reply(self.model, self.tokenizer, self.composer, question, memory,
                               require_coverage=True, cover_present_slots=True, max_new_tokens=72)
        copied = {SLOTS[item['slot']] for item in output['copied']}
        expected = {field for field, _ in fields} | {'time'}
        if copied != expected or output['token_ids'][-1:] != [self.tokenizer.eos_token_id]:
            return {'kind': 'clarify', 'answer': '这次没有生成完整消息，请核对字段和写作要求。', 'selected': selected}
        return {'kind': 'composed', 'answer': output['answer'], 'selected': selected, 'copied': sorted(copied)}

    def compose_from_dialogue(self, question):
        selection, pending = self.compose_selection, self.compose_pending
        self.compose_selection, self.compose_pending = (), None
        if pending is not None and (when := confirmed_time(question, answer_only=True)) is not None:
            selection, request = pending
            return self.compose_selected(request, when, selection)
        if not compose_followup(question):
            return None
        self.scope, self.pending = (), None
        self.partial_lookup = None
        self.spoken_pending = None
        if not selection:
            return {'kind': 'clarify', 'answer': '请先查阅同一人的两项记录，再告诉我要写什么。', 'selected': []}
        owner = selection[0][0].name
        fields = '和'.join(FIELDS[address.field] for address, _ in selection)
        request = f'请给{owner}{question}。请用已查到的{fields}。'
        when = confirmed_time(question)
        if when is None:
            self.compose_pending = selection, request
            return {'kind': 'clarify', 'answer': '请确认一个具体时间，例如「周五傍晚」。', 'selected': []}
        return self.compose_selected(request, when, selection)

    def ask_for_coordinate(self, partial):
        self.partial_lookup = partial
        return {'kind': 'clarify', 'answer': ask_lookup_coordinate(partial),
                'selected': [], 'reasons': ['incomplete_address']}

    @torch.inference_mode()
    def turn(self, question, today):
        if len(question) > 512:
            raise ValueError('每条消息最多 512 个字符。')
        presentation = None
        presentation_source = None
        ui_instance_id = None
        ui_generated_event_id = None
        ui_error = None
        state_response_template = None
        if self.revision_state is not None:
            self.revision_state.observe(question)
        if deferred_lookup(question):
            self.reset_dialogue()
            return {'kind': 'defer', 'answer': '好，等你想查时再说。', 'selected': [], 'reasons': []}
        if archive_lookup_canceled(question):
            self.reset_dialogue()
        pending_pair, self.pending_pair = self.pending_pair, ()
        if self.awake is not None:
            recent = self.awake[1]()
            if AWAKE_RECALL.fullmatch(question):
                return self.recall_awake(recent)
        if self.composer is not None:
            composed = self.compose_from_dialogue(question)
            if composed is not None:
                return composed
        catalog = self.store.catalog()
        enrolled = {address.name for address in catalog}
        switch = SWITCH_LOOKUP.fullmatch(question.strip()) if self.spoken is not None and len(self.scope) == 1 else None
        if switch is not None and eligible_spoken_lookup(question):
            body = switch['target']
            explicit = dialogue_targets(f'请查{body}', enrolled, FIELDS, ())
            literal = continue_partial_lookup(body, PartialLookup(), enrolled, FIELDS)
            target = literal.target() if literal is not None else None
            previous_address = self.scope[0]
            self.reset_dialogue()
            pending_pair = ()
            if target is not None and target.address in catalog:
                # Let a complete, literal request use the normal read path with no inherited address.
                question = f'请查{body}'
            else:
                if SWITCH_ALTERNATIVE.search(body) or len(explicit) > 1:
                    return self.ask_for_coordinate(PartialLookup())
                if explicit and explicit[0].address in catalog:
                    address = explicit[0].address
                    return self.ask_for_coordinate(PartialLookup(address.name, address.field))
                candidate = self.spoken(body, enrolled)
                if isinstance(candidate, MemoryAddress) and candidate in catalog and candidate != previous_address:
                    self.spoken_pending = candidate
                    return ask_spoken_approval(candidate)
                return self.ask_for_coordinate(PartialLookup())
        continued_pair = continue_lookup_pair(question, pending_pair, enrolled, FIELDS) if pending_pair else ()
        proposal, self.spoken_pending = self.spoken_pending, None
        approved = None
        if proposal is not None and eligible_spoken_lookup(question):
            decision, approved = resolve_spoken_proposal(question, proposal, enrolled, FIELDS)
            if decision == 'awaiting_confirmation':
                self.spoken_pending = proposal
                return ask_spoken_approval(proposal)
            if decision == 'declined':
                return {'kind': 'clarify', 'answer': '请重新告诉我要查谁的哪项记录。', 'selected': [],
                        'reasons': ['address_declined']}
        previous, self.partial_lookup = self.partial_lookup, None
        if previous and (slot := ambiguous_partial_reply(question, enrolled, FIELDS)):
            self.partial_lookup = previous
            label = {'owner': '姓名', 'field': '字段', 'query': '版次'}[slot]
            return {'kind': 'clarify', 'answer': f'请确认这次要查的{label}，一次选一个。',
                    'selected': [], 'reasons': ['ambiguous_address']}
        partial = approved or (continue_partial_lookup(question, previous, enrolled, FIELDS) if previous else None)
        if partial is None and self.pending is None and not continued_pair:
            partial = start_partial_lookup(question, enrolled, FIELDS)
        if partial is not None:
            self.scope, self.pending = (), None
            target = partial.target()
            if target is None:
                return self.ask_for_coordinate(partial)
            targets = (target,)
        elif continued_pair:
            targets = continued_pair
        else:
            targets = (dialogue_targets(question, enrolled, FIELDS, self.scope) if self.pending is None else
                       pending_followup_targets(question, enrolled, FIELDS, self.pending))
        if len(targets) == 1 and targets[0].source == 'unresolved_confirmed_reference':
            self.history, self.scope, self.pending = [], (), None
            return self.ask_for_coordinate(PartialLookup(query=targets[0].query))
        if not targets and self.spoken is not None and proposal is None and eligible_spoken_lookup(question):
            suggested = self.spoken(question, enrolled)
            if isinstance(suggested, PartialLookup):
                owner, field = suggested.owner, suggested.field
                supported = ((owner in enrolled and field is None)
                             or (owner is None and any(address.field == field for address in catalog)))
                if supported and suggested.query is None:
                    self.history, self.scope, self.pending = [], (), None
                    return self.ask_for_coordinate(suggested)
            elif suggested in catalog:
                self.history, self.scope, self.pending = [], (), None
                self.spoken_pending = suggested
                return ask_spoken_approval(suggested)
        proposals = iter(self.propose([item.evidence for item in targets
                                       if item.evidence is not None and item.address is not None]))
        targets = tuple(replace(item, query=next(proposals), evidence=None)
                        if item.evidence is not None and item.address is not None else item for item in targets)
        decisions = [resolve_address(catalog, item.address, item.query, today, retain_same_day=True) for item in targets]
        route = [number for number, _ in decisions]
        reasons = tuple(reason for _, reason in decisions)
        selected = []
        behavior = None
        previous_behavior, self.behavior_followup = self.behavior_followup, None
        if not targets:
            kind = 'chat'
            controlled, state_plan = guarded_state_answer(
                question,
                self.revision_state,
                self.state_template_router,
                self.behavior_embedding,
                self.tokenizer,
            )
            if state_plan is not None:
                state_response_template = state_plan.template_id
            if controlled is not None:
                answer = controlled
            else:
                behavior = routed_behavior_category(
                    question, self.behavior_router, self.behavior_embedding, self.tokenizer,
                )
                history = behavior_generation_history(behavior, self.history)
                generation_options = behavior_generation_options(behavior)
                followup_answer = conversation_control_answer(question, self.history)
                verified = None
                if followup_answer is None:
                    verified = execute_verified_task(question)
                    followup_answer = None if verified is None else verified.answer
                if (
                    verified is not None
                    and self.revision_state is not None
                    and hasattr(self.revision_state, 'record_verified_task')
                ):
                    self.revision_state.record_verified_task(question, verified)
                if (
                    self.generative_ui
                    and verified is not None
                    and verified.presentation is not None
                ):
                    presentation = verified.presentation
                    presentation_source = 'verified_tool'
                if followup_answer is None and previous_behavior is not None:
                    followup_answer = behavior_followup_answer(
                        previous_behavior[0],
                        previous_behavior[1],
                        previous_behavior[2],
                        question,
                    )
                if followup_answer is not None:
                    behavior = None
                if followup_answer is not None:
                    output = {'answer': followup_answer}
                else:
                    generation_question = question
                    if self.generative_ui:
                        generation_question = (
                            f'{question}\n\n[SPORA_UI_CONTRACT]\n'
                            f'{ui_model_instructions()}'
                        )
                    active_delta = self.behavior_overrides.get(behavior, self.behavior_delta)
                    if behavior is not None and active_delta:
                        with using_behavior_residual(self.behavior_blocks, active_delta):
                            output = generate(self.model, self.tokenizer, generation_question, history=history,
                                              max_new_tokens=self.ordinary_tokens, **generation_options)
                    else:
                        output = generate(self.model, self.tokenizer, generation_question, history=history,
                                          max_new_tokens=self.ordinary_tokens, **generation_options)
                answer = behavior_answer_for_question(behavior, question, output['answer'])
                answer = self.guard_constraint_answer(answer)
                self.consume_constraint_exception()
                if behavior in ('numbered_list', 'adverse_plan'):
                    self.behavior_followup = behavior, question, answer
        elif None in route or len(route) > 2 or len(set(route)) != len(route):
            kind = 'clarify'
            answer = clarify(catalog, targets, reasons, today)
        else:
            kind = 'read'
            labels = None
            read_question = question
            confirmed = len(targets) == 1 and targets[0].source == 'confirmed'
            if self.typed_lookup or confirmed or continued_pair or self.awake is not None:
                addresses = [target.address for target in targets]
                multi_person = len({address.name for address in addresses}) > 1
                labels = [f'{address.name}的{FIELDS[address.field]}' if multi_person else FIELDS[address.field]
                          for address in addresses]
            if confirmed:
                target = targets[0]
                version = {'current': '当前版', 'previous': '上一版'}.get(target.query.kind)
                if version is None:
                    version = f'第{target.query.coordinate}版'
                read_question = f'请查{target.address.name}的{FIELDS[target.address.field]}{version}。'
            if continued_pair:
                requested = '；'.join(f'{item.address.name}的{FIELDS[item.address.field]}' for item in targets)
                read_question = f'请分别列出已确认版次的记录名称：{requested}。'
            selected, output = reply_to_route(self.model, self.tokenizer, self.store, self.codebook, self.reader,
                                              read_question, route, history=self.history, labels=labels)
            answer = output['answer']
            if self.awake is not None and len(selected) == 1:
                observe, _, bind = self.awake
                field = targets[0].address.field
                observe(tuple(float(candidate == field) for candidate in FIELDS))
                bind(selected[0], field)
            if output['token_ids'] and output['token_ids'][-1] == self.tokenizer.eos_token_id:
                answer = answer.rstrip('，,、 ')
                if answer and answer[-1] not in '。！？.!?':
                    answer += '。'
        if self.generative_ui and isinstance(answer, str):
            ui_parts = extract_generative_ui(answer)
            if ui_parts.spec is not None:
                answer = ui_parts.text
                presentation = ui_parts.spec.as_dict()
                presentation_source = 'model_inference'
            elif ui_parts.error is not None:
                ui_error = ui_parts.error
                if (
                    self.revision_state is not None
                    and hasattr(self.revision_state, 'record_ui_validation_failed')
                ):
                    self.revision_state.record_ui_validation_failed(
                        question,
                        ui_error,
                        answer,
                    )
        if presentation is not None:
            spec = parse_generative_ui(presentation)
            ui_instance_id = ui_instance_id or uuid4().hex
            if (
                self.revision_state is not None
                and hasattr(self.revision_state, 'record_ui_generated')
            ):
                generated_event = self.revision_state.record_ui_generated(
                    question,
                    spec,
                    source=presentation_source or 'model_inference',
                    ui_instance_id=ui_instance_id,
                )
                ui_instance_id = generated_event['payload']['ui_instance_id']
                ui_generated_event_id = generated_event['event_id']
        self.scope = advance_scope(self.scope, targets, selected)
        self.pending = pending_after_lookup(catalog, targets, selected, reasons)
        self.pending_pair = pending_pair_after_lookup(catalog, targets, reasons, today)
        if self.pending_pair:
            self.compose_selection, self.compose_pending = (), None
        if (self.composer is not None and len(self.scope) == len(selected) == 2
                and self.scope[0].name == self.scope[1].name
                and {address.field for address in self.scope} in COMPOSE_PAIRS):
            self.compose_selection = tuple(zip(self.scope, selected, strict=True))
        if behavior_retains_dialogue(behavior):
            self.history = [*self.history, {'role': 'user', 'content': question},
                            {'role': 'assistant', 'content': answer}][-4:]
        result = {'kind': kind, 'answer': answer, 'selected': selected, 'reasons': list(reasons)}
        if state_response_template is not None:
            result['state_response_template'] = state_response_template
        if presentation is not None:
            result['presentation'] = presentation
            result['ui_instance_id'] = ui_instance_id
            if ui_generated_event_id is not None:
                result['ui_generated_event_id'] = ui_generated_event_id
        if ui_error is not None:
            result['ui_error'] = ui_error
        return result

    def recall_awake(self, recent):
        self.reset_dialogue()
        if recent is None:
            return {'kind': 'clarify', 'answer': '请告诉我要查谁的哪项记录和版次。', 'selected': []}
        number, field, _, _ = recent
        label = FIELDS[field]
        selected, output = reply_to_route(self.model, self.tokenizer, self.store, self.codebook, self.reader,
                                          f'请把刚才查到的{label}只报名称。', [number], labels=[label])
        return {'kind': 'read', 'answer': output['answer'], 'selected': selected, 'reasons': ['awake_recall']}

    def dispatch(self, line):
        if line == '/帮助':
            help_text = [HELP]
            if self.composer is not None:
                help_text.append(COMPOSE_HELP)
            if self.rating_choices is not None:
                help_text.append(RATING_HELP)
            if self.awake is not None:
                help_text.append(AWAKE_HELP)
            if self.spoken is not None:
                help_text.append('口语查阅会先询问人物和事项。确认后可回复「是，上一版」。')
                help_text.append('查到一项后可说「改查……」。若没有识别到目标，可回复姓名、事项和版次。')
            return {'kind': 'help', 'answer': '\n'.join(help_text)}
        if line == '/清空对话':
            self.reset_dialogue()
            return {'kind': 'reset', 'answer': '已清空本轮对话，记忆记录已保留。'}
        if self.rating_choices is not None:
            rating = self.rating_choices.dispatch(line)
            if rating is not None:
                self.reset_dialogue(keep_rating_context=True)
                return rating
        if line.startswith('/记 '):
            return self.save(line[3:], date.today())
        if line.startswith('/成句 '):
            return self.compose(line[4:], date.today())
        if line.startswith('/'):
            raise ValueError('命令未识别。输入 /帮助 查看用法。')
        return self.turn(line, date.today())


def artifacts(reader_dir, normalizer_dir):
    reader, normalizer, writer = reader_dir / 'head.pt', normalizer_dir / 'normalizers.pt', SOURCE / 'adapters.pt'
    reader_report = json.loads((reader_dir / 'result.json').read_text(encoding='utf-8'))
    normalizer_report = json.loads((normalizer_dir / 'guarded.json').read_text(encoding='utf-8'))
    paths = (base.MODEL / 'model.safetensors', base.MODEL / 'tokenizer.json', base.MODEL / 'tokenizer_config.json', writer)
    sources = {path.name: base.sha(path) for path in paths}
    expected = {Path(path).name: digest for path, digest in reader_report['sources'].items()}
    reader_digest = base.sha(reader)
    if (sources['model.safetensors'] != base.WEIGHT_SHA or any(expected.get(file) != digest for file, digest in sources.items())
            or reader_digest != reader_report['head_sha256']
            or reader_digest not in (digest for path, digest in normalizer_report['sources'].items() if Path(path).name == 'head.pt')
            or base.sha(normalizer) != normalizer_report['normalizer_sha256']):
        raise ValueError('本机模型、记忆读出与口语核验文件不匹配。')
    binding = sha256(json.dumps({'codec': 'lexical-fast-weights-v1', 'sources': sources}, sort_keys=True).encode()).hexdigest()
    return reader, normalizer, writer, binding


def composition_head(directory, width, device):
    report = json.loads((directory / 'result.json').read_text(encoding='utf-8'))
    candidate = directory / 'typed_time.pt'
    if base.sha(candidate) != report['head_sha256']['typed_time']:
        raise ValueError('成句模型与评测文件不匹配。')
    (control_path, control_digest), = ((path, digest) for path, digest in report['sources'].items()
                                     if Path(path).name == 'result.json')
    control = Path(control_path)
    if base.sha(control) != control_digest:
        raise ValueError('成句模型的底座评测文件不匹配。')
    parent = json.loads(control.read_text(encoding='utf-8'))['sources']
    expected_sources = {'model.safetensors': base.WEIGHT_SHA, 'tokenizer.json': base.sha(base.MODEL / 'tokenizer.json')}
    for name, digest in expected_sources.items():
        if not any(Path(path).name == name and value == digest for path, value in parent.items()):
            raise ValueError('成句模型的底座或分词器不匹配。')
    state = torch.load(candidate, map_location='cpu', weights_only=True)
    head = VersionReplyActions(width, state['scaffold_tokens'], slots=len(SLOTS))
    head.load_state_dict(state)
    return head.eval().to(device)


@contextmanager
def local_model(recurrent, *, integrated_checkpoint=None, attention_mode='recurrent', expected_layers=None):
    if integrated_checkpoint is not None:
        model = load_full_streamed(stage_output_projection=True)
        runtime = load_integrated_runtime(integrated_checkpoint, model, base.MODEL, disposable_base=True)
        runtime.decoder.eval().requires_grad_(False)
        model.lm_head.to(model.device)
        yield model
        return
    if recurrent is None:
        yield load_full_streamed()
        return
    from scripts.benchmark_spora_recurrent_dialogue import extend_positions, using

    checkpoint, *layers = recurrent
    model = load_full_streamed(stage_output_projection=True)
    rotary = model.model.rotary_emb
    runtime = load_integrated_runtime(checkpoint, model, base.MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    limit = 2048
    if decoder.position_table_max_position is None or decoder.position_table_max_position > limit:
        raise ValueError('循环版需要经验证的位置表。')
    if decoder.position_table_max_position < limit:
        extend_positions(decoder, rotary, limit)
    replacements = load_recurrent_replacements(decoder, layers, base.sha(checkpoint))
    expected = expected_layers or ((22,) if len(layers) == 1 else (19, 22))
    if tuple(replacements) != expected:
        raise ValueError(f'循环注意力权重须依次对应这些层：{", ".join(map(str, expected))}。')
    torch.cuda.empty_cache()
    model.lm_head.to(model.device)

    def check_position(_module, inputs):
        if int(inputs[1].amax()) >= limit:
            raise ValueError('循环版对话超出 2048 词元上限，请清空对话或缩短消息。')

    hook = model.model.rotary_emb.register_forward_pre_hook(check_position)
    try:
        with using(replacements, attention_mode):
            yield model
    finally:
        hook.remove()


def main(args):
    torch.set_num_threads(2)
    interactive = sys.stdin.isatty() and not args.json
    if interactive:
        print('正在校验并加载本机模型，首次打开可能需要约一分钟。', flush=True)
    reader_path, normalizer_path, writer_path, binding = artifacts(args.reader, args.normalizer)
    with local_model(args.recurrent, integrated_checkpoint=args.integrated_checkpoint,
                     expected_layers=args.recurrent_indices) as model:
        run_chat(args, model, reader_path, normalizer_path, writer_path, binding, interactive)


def spoken_lookup_planner(folder, recurrent, model, tokenizer):
    from scripts.audit_spora_spoken_query_plan import DEPTH, QueryPlanProbe, predict, proposed_address, vectors

    report = json.loads((folder / 'result.json').read_text(encoding='utf-8'))
    candidate = folder / 'public.pt'
    identifiers = {Path(path).resolve(): digest for path, digest in report['sources'].items()}
    sources = [recurrent[0], *(path / 'attention.pt' for path in recurrent[1:])]
    if (base.sha(candidate) != report['results']['public']['probe_sha256']
            or any(identifiers.get(path.resolve()) != base.sha(path) for path in sources)):
        raise ValueError('口语查阅模型与循环骨干不匹配。')
    cutoff = report.get('address_proposal', {}).get('threshold', report['results']['public']['threshold'])
    if not isinstance(cutoff, (int, float)) or not 0 <= cutoff <= 1.000001:
        raise ValueError('口语查阅阈值不合法。')
    head = QueryPlanProbe(model.config.hidden_size).eval()
    head.load_state_dict(torch.load(candidate, map_location='cpu', weights_only=True))
    extract = FrozenTurnFeatures(SimpleNamespace(base=model), tokenizer, depth=DEPTH)

    def propose(question, enrolled):
        if not any(name in question for name in enrolled):
            return None
        # Multiple mentioned people are scored by the same head used in the audit.
        if sum(name in question for name in enrolled) > 2:
            return None
        feature, (names,) = vectors(extract, [question], enrolled, 'user-span')
        (scored,) = predict(head, feature)
        return proposed_address(scored, names, cutoff)

    return propose


def run_chat(args, model, reader_path, normalizer_path, writer_path, binding, interactive):
    tokenizer = base.AutoTokenizer.from_pretrained(base.MODEL, local_files_only=True, trust_remote_code=False)
    width = model.config.hidden_size
    state = torch.load(reader_path, map_location='cpu', weights_only=True)
    reader = VersionReplyActions(width, state['scaffold_tokens'], slots=2)
    reader.load_state_dict(state)
    composer = composition_head(args.composition, width, model.device) if args.composition is not None else None
    extractor = FrozenTurnFeatures(SimpleNamespace(base=model), tokenizer, depth=len(model.model.layers))
    proposer = TemporalProposals(extractor, width, torch.load(normalizer_path, map_location='cpu', weights_only=True)['final_layer'])
    spoken = (spoken_lookup_planner(args.spoken_lookup, args.recurrent, model, tokenizer)
              if args.spoken_lookup is not None else None)

    def propose(evidence):
        if args.recurrent is None:
            return proposer(evidence)
        return [proposer([text])[0] for text in evidence]

    settings = torch.load(writer_path, map_location='cpu', weights_only=True)
    args.profile.mkdir(parents=True, exist_ok=True)
    database = args.profile / 'versions.sqlite3'
    with VersionStore(database, binding, create=not database.exists()) as store, ExitStack() as resources:
        rating_path = args.profile / 'rating-choices.sqlite3'
        rating = (RatingChoiceCommands(resources.enter_context(RatingChoiceStore(rating_path, binding)))
                  if args.rating_choices else None)
        awake = None
        lines = terminal_lines(interactive)
        if args.awake_state is not None:
            path = args.awake_state.resolve()
            recurrent = ([args.recurrent[0], *(folder / 'attention.pt' for folder in args.recurrent[1:])]
                         if args.recurrent else [])
            protected = (database, args.awake_core, reader_path, normalizer_path, writer_path,
                         base.MODEL / 'model.safetensors', *recurrent)
            if args.spoken_lookup is not None:
                protected += (args.spoken_lookup / 'public.pt', args.spoken_lookup / 'result.json')
            if args.role_drafts is not None:
                protected += (args.role_drafts / 'head.pt', args.role_drafts / 'result.json')
            if rating is not None or rating_path.exists():
                protected += (rating_path,)
            if path in {file.resolve() for file in protected}:
                raise ValueError('在线状态需要使用独立文件。')
            individual = {'codec': binding, 'profile': str(database.resolve()),
                          'backbone': [base.sha(file) for file in recurrent]}

            def report(status):
                if args.json:
                    print(json.dumps({'kind': 'awake', 'status': status}, ensure_ascii=False), flush=True)
                else:
                    print(f"孢子> {status['mode']}，已执行 {status['neural_steps']} 次内部更新。", flush=True)

            lines, observe, consume, bind = resources.enter_context(awake_chat_lines(
                model, sys.stdin, path, args.awake_core, individual, report, topic_labels=FIELDS,
                clear_topics_on_sleep=True, core_device='cpu',
            ))
            awake = (observe, consume, bind)
        revision = None
        if args.learned_revision_head is not None:
            revision = LearnedRevisionState.from_files(
                args.learned_revision_head, args.learned_revision_result, model, tokenizer,
                state_path=args.profile / 'learned-revision-state.json',
                tensor_primary=args.learned_tensor_primary,
                constraint_slot_router_dir=args.constraint_slot_router_dir,
            )
        elif args.typed_revision_state:
            revision = RevisionState()
        behavior_blocks = {}
        behavior_delta = None
        behavior_overrides = {}
        behavior_router = BehaviorRouter.load(args.behavior_router) if args.behavior_router is not None else None
        state_template_router = (
            StateTemplateRouter.load(args.state_template_router)
            if args.state_template_router is not None
            else None
        )
        if args.behavior_residual is not None or args.behavior_list_residual is not None:
            for index in (22, 24, 27):
                container = model.model.layers[index]
                block = container.layer if container.__class__.__name__ == '_MemoryDecoderLayer' else container
                if not isinstance(block, SPORAResidualBlock):
                    raise ValueError(f'第 {index} 层不是普通行为残差块。')
                behavior_blocks[index] = block
        if args.behavior_residual is not None:
            behavior_delta = load_residual_delta(args.behavior_residual, behavior_blocks)
        if args.behavior_list_residual is not None:
            behavior_overrides['numbered_list'] = load_residual_delta(
                args.behavior_list_residual,
                behavior_blocks,
            )
        chat = VersionChat(store, model, tokenizer, reader.eval().to(model.device), propose, settings,
                           ordinary_tokens=args.reply_tokens, composer=composer, typed_lookup=args.recurrent is not None,
                           awake=awake, spoken=spoken, rating_choices=rating,
                           typed_revision_state=args.typed_revision_state, revision_state=revision,
                           behavior_blocks=behavior_blocks, behavior_delta=behavior_delta,
                           behavior_overrides=behavior_overrides,
                           behavior_router=behavior_router,
                           generative_ui=args.generative_ui,
                           state_template_router=state_template_router)
        recovery_store = getattr(args, 'recovery_store', None)
        if recovery_store is not None:
            recovery = verify_recovery_bundle(
                recovery_store,
                chat.decoder.base.model.layers,
                repair=bool(getattr(args, 'recovery_repair', False)),
            )
            if interactive and not getattr(args, 'json', False):
                print(
                    '恢复蓝图已校验：'
                    f"{recovery['recovery']['status']}，"
                    f"bundle={recovery['bundle_id']}",
                    flush=True,
                )
        drafts = None
        if args.role_drafts is not None:
            from scripts.spora_role_draft_commands import HELP as DRAFT_HELP, NATURAL_HELP, REVIEW_HELP, RoleDraftCommands
            drafts = RoleDraftCommands(args.role_drafts, args.recurrent, chat, natural=args.natural_role_drafts,
                                       review=args.draft_confirmation)
        if interactive:
            backend = {(): '原始注意力版', (22,): '第 22 层循环注意力试验版',
                       (19, 22): '第 19、22 层循环注意力版',
                       (22, 24): '第 22、24 层循环注意力试验版'}[args.recurrent_indices]
            print(f'孢子版本记忆已就绪。当前使用{backend}。输入 /帮助 查看用法。', flush=True)

        def record_ui_render(spec, result):
            state = chat.revision_state
            if state is not None and hasattr(state, 'record_ui_rendered'):
                state.record_ui_rendered(
                    spec,
                    'terminal-markdown-v1',
                    ui_instance_id=result['ui_instance_id'],
                    generated_event_id=result.get('ui_generated_event_id'),
                )

        def record_ui_render_failure(spec, result, error):
            state = chat.revision_state
            if state is not None and hasattr(state, 'record_ui_render_failed'):
                state.record_ui_render_failed(
                    spec,
                    'terminal-markdown-v1',
                    sanitize_terminal_text(error),
                    ui_instance_id=result['ui_instance_id'],
                    generated_event_id=result['ui_generated_event_id'],
                )

        for raw in lines:
            line = raw.strip()
            if line == '/退出':
                break
            if not line:
                continue
            try:
                result = None if drafts is None else drafts.dispatch(line)
                if result is None:
                    result = chat.dispatch(line)
                    if drafts is not None and line == '/帮助':
                        result['answer'] += '\n' + DRAFT_HELP
                        if args.natural_role_drafts:
                            result['answer'] += '\n' + NATURAL_HELP
                        if args.draft_confirmation:
                            result['answer'] += '\n' + REVIEW_HELP
                    elif drafts is not None and line == '/清空对话':
                        drafts.clear()
            except (ValueError, sqlite3.Error) as error:
                result = {'kind': 'error', 'answer': str(error)}
            if args.json:
                output = json.dumps(result, ensure_ascii=False)
            else:
                try:
                    answer = format_terminal_result(
                        result,
                        generative_ui=args.generative_ui,
                        on_rendered=record_ui_render,
                        on_failed=record_ui_render_failure,
                    )
                except (OSError, ValueError, sqlite3.Error):
                    answer = format_terminal_result(
                        result,
                        generative_ui=args.generative_ui,
                    )
                    if result.get('presentation') is not None:
                        answer += '\n\n界面已生成，但渲染记录写入失败。'
                output = f'孢子> {answer}'
            print(output, flush=True)


def terminal_lines(interactive):
    while True:
        try:
            yield input('你> ' if interactive else '')
        except (EOFError, KeyboardInterrupt):
            return


if __name__ == '__main__':
    configure_stdio_utf8()
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--profile', type=Path, default=Path('runs/spora-local-profile'))
    cli.add_argument('--reader', type=Path, default=Path('runs/spora-dual-version-reply-v1'))
    cli.add_argument('--normalizer', type=Path, default=Path('runs/spora-version-normalizer-v1'))
    cli.add_argument('--composition', type=Path, help='Enable the audited typed composition head')
    recurrent_options = cli.add_mutually_exclusive_group()
    recurrent_options.add_argument('--recurrent', nargs=3, type=Path, metavar=('CHECKPOINT', 'LAYER19', 'LAYER22'),
                                   help='Load the integrated recurrent SPORA checkpoint and both layer directories')
    recurrent_options.add_argument('--recurrent-layer22', nargs=2, type=Path, dest='recurrent',
                                   metavar=('CHECKPOINT', 'LAYER22'), help='Try the layer-22-only recurrent layout')
    recurrent_options.add_argument('--recurrent-layers22-24', nargs=3, type=Path, dest='layers22_24',
                                   metavar=('CHECKPOINT', 'LAYER22', 'LAYER24'), help='Try recurrent layers 22 and 24')
    recurrent_options.add_argument('--integrated-checkpoint', type=Path,
                                   help='Load one integrated parent checkpoint without external recurrent weights')
    cli.add_argument('--awake-state', type=Path, help='Run and persist the online CPU state')
    cli.add_argument('--awake-core', type=Path, default=Path('runs/p24-awake/core-seed7.pt'))
    cli.add_argument('--spoken-lookup', type=Path, help='Propose a memory address for explicit confirmation')
    cli.add_argument('--rating-choices', action='store_true', help='Enable the local rating decision workspace')
    cli.add_argument('--role-drafts', type=Path, help='Enable the experimental session-local role drafts')
    cli.add_argument('--natural-role-drafts', action='store_true', help='Accept supported Chinese draft instructions')
    cli.add_argument('--draft-confirmation', action='store_true', help='Preview the current draft revision before applying an operation')
    cli.add_argument('--typed-revision-state', action='store_true',
                     help='Use the bounded role and transfer state controller')
    cli.add_argument('--learned-revision-head', type=Path,
                     help='Use learned span extraction for revision state')
    cli.add_argument('--learned-revision-result', type=Path,
                     help='Calibration result for the learned revision head')
    cli.add_argument('--constraint-slot-router-dir', type=Path,
                     help='Directory containing action.pt and family.pt')
    cli.add_argument('--learned-tensor-primary', action='store_true',
                     help='Read role and holder values from the low-rank tensor first')
    cli.add_argument('--behavior-residual', type=Path,
                     help='Conditional residual delta for identity, time and numbered-list intents')
    cli.add_argument('--behavior-list-residual', type=Path,
                     help='Override the residual for numbered-list intent')
    cli.add_argument('--behavior-router', type=Path,
                     help='Frozen-embedding behavior intent router')
    cli.add_argument('--recovery-store', type=Path,
                     help='Verify the active immutable recovery bundle at startup')
    cli.add_argument('--recovery-repair', action='store_true',
                     help='Apply an exact recovery blueprint in memory when verification finds damage')
    cli.add_argument('--generative-ui', action='store_true',
                     help='Ask the model for validated declarative UI and render it locally')
    cli.add_argument('--state-template-router', type=Path,
                     help='Use the calibrated router for exact structured-state responses')
    cli.add_argument('--reply-tokens', type=int, default=72)
    cli.add_argument('--json', action='store_true', help='Emit one JSON record per stdin line')
    options = cli.parse_args()
    if options.recovery_repair and options.recovery_store is None:
        cli.error('--recovery-repair requires --recovery-store')
    if not 1 <= options.reply_tokens <= 256:
        cli.error('--reply-tokens must be between 1 and 256')
    single_layer = len(options.recurrent or ()) == 2
    if options.integrated_checkpoint is not None:
        options.recurrent_indices = ()
    elif options.layers22_24 is not None:
        options.recurrent = options.layers22_24
        options.recurrent_indices = (22, 24)
    else:
        options.recurrent_indices = {0: (), 2: (22,), 3: (19, 22)}[len(options.recurrent or ())]
    if options.role_drafts is not None and not single_layer:
        cli.error('--role-drafts requires the --recurrent-layer22 layout')
    if options.natural_role_drafts and options.role_drafts is None:
        cli.error('--natural-role-drafts requires --role-drafts')
    if options.draft_confirmation and options.role_drafts is None:
        cli.error('--draft-confirmation requires --role-drafts')
    if options.typed_revision_state and options.integrated_checkpoint is None:
        cli.error('--typed-revision-state requires --integrated-checkpoint')
    if bool(options.learned_revision_head) != bool(options.learned_revision_result):
        cli.error('--learned-revision-head and --learned-revision-result are required together')
    if options.learned_revision_head is not None and options.integrated_checkpoint is None:
        cli.error('--learned-revision-head requires --integrated-checkpoint')
    if options.learned_revision_head is not None and options.typed_revision_state:
        cli.error('Choose symbolic or learned revision state, not both')
    if options.learned_tensor_primary and options.learned_revision_head is None:
        cli.error('--learned-tensor-primary requires --learned-revision-head')
    if (
        options.state_template_router is not None
        and options.learned_revision_head is None
        and not options.typed_revision_state
    ):
        cli.error('--state-template-router requires a revision state controller')
    if options.profile is None:
        profile_names = {
            (22,): 'runs/spora-version-chat-layer22',
            (22, 24): 'runs/spora-version-chat-layers22-24',
        }
        options.profile = Path(
            'runs/spora-version-chat-revision-v3'
            if options.integrated_checkpoint is not None
            else profile_names.get(options.recurrent_indices, 'runs/spora-version-chat-local')
        )
    if options.spoken_lookup is not None and options.recurrent_indices != (19, 22):
        cli.error('--spoken-lookup requires the two-layer --recurrent layout')
    try:
        main(options)
    except (OSError, ValueError, KeyError, sqlite3.Error) as error:
        cli.exit(1, f'孢子未能启动。{error}\n')
