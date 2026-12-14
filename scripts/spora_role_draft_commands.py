"""Optional commands for the neural reader and session-local location drafts."""

from dataclasses import dataclass
import json
from pathlib import Path
import re
from unicodedata import normalize

import torch

from scripts.audit_spora_fast_weight_lexical_write import base, tokens
from scripts.audit_spora_role_working_state import encode_locations, generate, make_head
from scripts.audit_spora_versioned_memory_generation import read_versions
from spora.research_role_draft_language import concerns_draft, parse_draft_instruction
from spora.research_role_drafts import RoleDraftBook
from spora.research_role_working_state import RoleWorkingState


HELP = ('/草拟地点 动作甲 | 动作乙；/补地点 动作 | 地点；/地点草案；'
        '/确认地点 可提交整份，后接动作名表示只提交该项；/撤回地点；/报地点 动作甲 | 动作乙。')
NATURAL_HELP = '草案打开后，也可说「把装订的地点改到柳台」「只确认装订」或「撤回这份地点草案」。'
COMMANDS = {'/草拟地点', '/补地点', '/地点草案', '/确认地点', '/撤回地点', '/报地点'}
NAME = re.compile(r'[\u3400-\u9fff]{1,12}')


REVIEW_HELP = ('地点提交和撤回会先列出待办内容。核对后回复「确认提交」或「确认撤回」。'
               '回复「取消这次地点操作」可以保留草案。')
REVIEW_WORDS = {'confirm': '提交', 'retract': '撤回'}
REVIEW_REPLIES = {'确认提交': 'confirm', '确认撤回': 'retract', '取消这次地点操作': 'cancel'}


@dataclass(frozen=True)
class DraftReview:
    handle: str
    operation: str
    role: str | None


class RoleDraftCommands:
    def __init__(self, directory, recurrent, chat, *, natural=False, review=False):
        artifact = directory / 'head.pt'
        report = json.loads((directory / 'result.json').read_text(encoding='utf-8'))
        sources = {Path(path).resolve(): digest for path, digest in report['sources'].items()}
        checkpoint, layer = recurrent
        if (not report['copy_role'] or report['head_sha256'] != base.sha(artifact)
                or any(sources.get(path.resolve()) != base.sha(path) for path in
                       (checkpoint, layer / 'attention.pt', base.MODEL / 'tokenizer.json'))):
            raise ValueError('地点草案读出文件与本机第 22 层不匹配。')
        self.weights = torch.load(artifact, map_location='cpu', weights_only=True)['weights']
        self.chat = chat
        self.natural = natural
        self.review = review
        self.clear()

    def clear(self):
        self.book = RoleDraftBook()
        self.pending_review = None

    def _pending(self):
        if self.book.pending is None:
            raise ValueError('当前没有地点草案。')
        return self.book.pending

    def _pair(self, raw):
        parts = tuple(part.strip() for part in raw.split('|'))
        if len(parts) != 2 or not all(NAME.fullmatch(part) for part in parts) or parts[0] == parts[1]:
            raise ValueError('请输入两个不同的动作，用 | 分开。')
        return parts

    @torch.inference_mode()
    def _stage_locations(self, locations):
        draft = self._pending()
        if not locations or len(locations) != len(dict(locations)) or set(dict(locations)) - set(draft.required):
            raise ValueError('请输入当前草案中的动作和地点。')
        model, tokenizer = self.chat.model, self.chat.tokenizer
        inputs = {value: tokens(tokenizer, value) for _, value in locations}
        if any(not NAME.fullmatch(value) or not 1 <= len(ids) <= 4 or set(ids) & set(tokenizer.all_special_ids)
               for value, ids in inputs.items()):
            raise ValueError('请使用一至四个词元的中文地点名。')
        weights = encode_locations(model, tokenizer, self.chat.columns, self.chat.settings, inputs)
        readback = read_versions({value: [(weight.keys, weight.values)] for value, weight in weights.items()}, self.chat.codebook)
        if any(readback[value][0].tolist() != ids for value, ids in inputs.items()):
            raise ValueError('地点暂未通过张量读回检查。')
        updated = self.book.stage(draft.handle, {role: weights[value] for role, value in locations})
        roles = [role for role, _ in locations]
        detail = {'role': roles[0]} if len(roles) == 1 else {'roles': roles}
        return {'kind': 'draft_staged', 'answer': f"已暂存{'、'.join(roles)}的地点，等待确认。",
                'missing': list(updated.missing), **detail}

    @torch.inference_mode()
    def _read(self, raw):
        roles = self._pair(raw)
        confirmed = dict(self.book.confirmed.entries)
        missing = [role for role in roles if role not in confirmed]
        if missing:
            return {'kind': 'draft_unconfirmed', 'answer': '这些动作的地点还未确认：' + '、'.join(missing), 'missing': missing}
        memory = RoleWorkingState(tuple((role, confirmed[role]) for role in roles))
        model, tokenizer = self.chat.model, self.chat.tokenizer
        head = make_head(model, tokenizer, self.weights['scaffold_tokens'], roles)
        head.load_state_dict(self.weights, strict=True)
        head.to(model.device).eval().requires_grad_(False)
        result = generate(model, tokenizer, head, f'用一句话说清{roles[0]}和{roles[1]}各在哪。', memory,
                          roles, self.chat.codebook, copy_role=True)
        return {'kind': 'draft_read', 'answer': result['answer'], 'roles': list(roles),
                'copies': len(result['copied']), 'ended': result['token_ids'][-1:] == [tokenizer.eos_token_id]}

    def dispatch(self, line):
        if self.review:
            answer = normalize('NFKC', line).strip().rstrip('。！!').strip()
            if answer in REVIEW_REPLIES:
                return self._accept_review(REVIEW_REPLIES[answer])
        command, _, raw = line.partition(' ')
        raw = raw.strip()
        if command not in COMMANDS:
            draft = self.book.pending
            if self.natural and not line.startswith('/'):
                if draft is not None:
                    instruction = parse_draft_instruction(line, draft.required, draft.missing)
                    if instruction is not None:
                        return self._apply_natural(draft, instruction)
                if concerns_draft(line, () if draft is None else draft.required):
                    if draft is None:
                        return {'kind': 'draft_no_active', 'answer': '当前没有地点草案。'}
                    return self._status(draft)
            return None
        if command == '/报地点':
            return self._read(raw)
        if command == '/草拟地点':
            draft = self.book.begin(self._pair(raw))
            return {'kind': 'draft_opened', 'answer': '已开地点草案，请补地点。', 'missing': list(draft.missing)}
        if command == '/补地点':
            role, separator, value = raw.partition('|')
            if not separator:
                raise ValueError('请输入当前草案中的动作和地点。')
            return self._stage_locations(((role.strip(), value.strip()),))
        draft = self._pending()
        if raw and command != '/确认地点':
            raise ValueError('此命令不需要参数。')
        if command == '/地点草案':
            return self._status(draft)
        if command == '/撤回地点':
            return self._request_operation(draft, 'retract')
        return self._request_operation(draft, 'confirm', raw or None)

    def _apply_natural(self, draft, instruction):
        if instruction.action == 'stage':
            return self._stage_locations(instruction.locations)
        return self._request_operation(draft, instruction.action, instruction.roles[0] if instruction.roles else None)

    def _request_operation(self, draft, operation, role=None):
        if not self.review:
            return self._retract(draft) if operation == 'retract' else self._confirm(draft, role)
        if role is not None and role not in draft.required:
            raise ValueError('该动作不在当前草案中。')
        selected = (role,) if role is not None else draft.required
        missing = [name for name in selected if name in draft.missing]
        if operation == 'confirm' and missing:
            self.pending_review = None
            return {'kind': 'draft_held', 'answer': '请先补齐要提交的地点。', 'missing': missing}
        changes = dict(draft.changes.entries)
        records = {name: [(changes[name].keys, changes[name].values)] for name in selected if name in changes}
        readback = read_versions(records, self.chat.codebook)
        values = {name: self.chat.tokenizer.decode(ids[0].tolist()) for name, ids in readback.items()}
        text = '、'.join(f'{name}在{values[name]}' if name in values else f'{name}还未填地点' for name in selected)
        label = REVIEW_WORDS[operation]
        self.pending_review = DraftReview(draft.handle, operation, role)
        return {'kind': 'draft_review', 'operation': operation, 'roles': list(selected), 'values': values,
                'answer': f'准备{label}：{text}。请回复「确认{label}」或「取消这次地点操作」。'}

    def _accept_review(self, operation):
        review = self.pending_review
        if review is None:
            return {'kind': 'draft_review_none', 'answer': '当前没有待核对的地点操作。'}
        draft = self.book.pending
        if operation == 'cancel':
            self.pending_review = None
            return {'kind': 'draft_review_cancelled', 'answer': '已取消这次操作，草案和已确认地点保持原样。'}
        if draft is None or draft.handle != review.handle:
            self.pending_review = None
            return {'kind': 'draft_review_expired', 'answer': '地点草案有新版本，请重新核对。'}
        if review.operation != operation:
            label = REVIEW_WORDS[review.operation]
            return {'kind': 'draft_review_mismatch', 'operation': review.operation,
                    'answer': f'当前待核对的是{label}。请回复「确认{label}」或「取消这次地点操作」。'}
        self.pending_review = None
        return self._retract(draft) if operation == 'retract' else self._confirm(draft, review.role)

    def _retract(self, draft):
        self.book.retract(draft.handle)
        return {'kind': 'draft_retracted', 'answer': '已撤回尚未确认的地点。'}

    def _status(self, draft):
        missing = list(draft.missing)
        answer = '草案还缺：' + '、'.join(missing) + '。' if missing else '草案地点已齐，等待确认。'
        return {'kind': 'draft_status', 'answer': answer, 'missing': missing}

    def _confirm(self, draft, role):
        changed = self.book.confirm(draft.handle, one_role=role)
        if not changed:
            return {'kind': 'draft_held', 'answer': '还有地点未补齐，请补齐后再确认。', 'missing': list(draft.missing)}
        return {'kind': 'draft_confirmed', 'answer': '已确认地点：' + '、'.join(changed), 'roles': list(changed)}
