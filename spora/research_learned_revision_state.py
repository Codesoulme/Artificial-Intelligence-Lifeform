"""Runtime bridge from frozen hidden states to bounded revision state."""

import hashlib
import json
import os
from pathlib import Path
import re
from types import SimpleNamespace

import torch

from scripts.audit_spora_dialogue_working_state import FrozenTurnFeatures
from spora.research_revision_span_scorer import RevisionSpanScorer, candidate_matrix, decode
from spora.research_revision_spans import RevisionSpan
from spora.research_revision_projection import build_projection, save_projection
from spora.research_revision_state import RevisionState
from spora.language_training import atomic_save


class LearnedRevisionState:
    def __init__(self, state, head, thresholds, extractor, *, state_path=None, head_sha256=None,
                 embedding=None, tokenizer=None, association_path=None, tensor_primary=False):
        self.state, self.head, self.thresholds, self.extractor = state, head, thresholds, extractor
        self.state_path, self.head_sha256 = state_path, head_sha256
        self.embedding, self.tokenizer = embedding, tokenizer
        self.association_path = association_path
        self.tensor_primary = tensor_primary
        self.projection = None
        self.notice = None
        if state_path is not None:
            self._load()
        self._rebuild_associations()

    @classmethod
    def from_files(cls, head_path, result_path, model, tokenizer, *, depth=28, state_path=None,
                   tensor_primary=False):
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
        if state_path is not None:
            association_path = (
                state_path.with_name('learned-revision-associations.pt')
                if state_path.name == 'learned-revision-state.json'
                else state_path.with_name(state_path.stem + '-associations.pt')
            )
        return cls(RevisionState(), head, thresholds, extractor, state_path=state_path,
                   head_sha256=head_sha256, embedding=model.get_input_embeddings().weight.detach(),
                   tokenizer=tokenizer, association_path=association_path,
                   tensor_primary=tensor_primary)

    def _load(self):
        if self.state_path is None or not self.state_path.exists():
            return
        payload = json.loads(self.state_path.read_text(encoding='utf-8'))
        if (payload.get('format') != 'spora-learned-revision-state-v1'
                or payload.get('head_sha256') != self.head_sha256):
            raise ValueError('Persisted revision state belongs to a different learned head')
        state = payload.get('state')
        if not isinstance(state, dict):
            raise ValueError('Invalid persisted revision state')
        self.state.roles = dict(state.get('roles', {}))
        self.state.holders = dict(state.get('holders', {}))
        self.state.lenders = dict(state.get('lenders', {}))
        self.state.names = set(state.get('names', ()))
        legacy_focus = state.get('focus')
        self.state.role_focus = state.get('role_focus', legacy_focus)
        self.state.holder_focus = state.get('holder_focus', legacy_focus)
        self.state.history = list(state.get('history', ()))

    def _save(self):
        if self.state_path is None:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            'format': 'spora-learned-revision-state-v1',
            'head_sha256': self.head_sha256,
            'state': {
                'roles': self.state.roles,
                'holders': self.state.holders,
                'lenders': self.state.lenders,
                'names': sorted(self.state.names),
                'focus': self.state.role_focus,
                'role_focus': self.state.role_focus,
                'holder_focus': self.state.holder_focus,
                'history': self.state.history,
            },
        }
        temporary = self.state_path.with_name(self.state_path.name + '.tmp')
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        os.replace(temporary, self.state_path)

    def reset(self):
        self.state.reset()
        self.projection = None
        self.notice = None
        if self.association_path is not None:
            atomic_save({}, self.association_path)
        self._save()

    def _rebuild_associations(self):
        if self.embedding is None or self.tokenizer is None or self.association_path is None:
            return
        if not self.state.roles and not self.state.holders and not self.state.lenders:
            self.projection = None
            atomic_save({}, self.association_path)
            return
        projection, _, _ = build_projection(
            self.embedding, self.tokenizer, self.state.roles, self.state.holders,
            self.state.lenders,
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
        self.association_path.parent.mkdir(parents=True, exist_ok=True)
        save_projection(projection, self.association_path)
        self.projection = projection

    @torch.inference_mode()
    def observe(self, text):
        if re.search(r"撤回|撤销刚才|恢复刚才|退回上一步", text):
            self.notice = '已撤回刚才的更新。' if self.state.undo() else '没有可撤回的更新。'
            self._rebuild_associations()
            self._save()
            return
        if re.search(r"谁|什么|多少|哪里|哪一|吗|？|\?", text):
            return
        hidden = self.extractor([text])[0].float()[:len(text)]
        features, candidates = candidate_matrix(hidden.half(), text)
        scores = self.head(features.unsqueeze(0), torch.ones(1, len(candidates), dtype=torch.bool))[0]
        selected = decode(scores, candidates, text, self.thresholds)
        before = self.state.snapshot()
        history_length = len(self.state.history)
        spans = [RevisionSpan(kind, candidate.start, candidate.start + candidate.length)
                 for kind, candidate in selected]
        try:
            self.state.observe_spans(text, spans)
            if self.state.snapshot() != before:
                self._rebuild_associations()
                self._save()
                self.notice = '记住了。'
        except Exception:
            self.state.restore(before)
            del self.state.history[history_length:]
            raise

    def _tensor_answer(self, question):
        if self.projection is None or self.embedding is None or self.tokenizer is None:
            return None

        def query_vector(text):
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            if not ids:
                return None
            return self.embedding[torch.tensor(ids, device=self.embedding.device)].float().mean(0)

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
        if self.notice is not None:
            notice, self.notice = self.notice, None
            return notice
        if self.tensor_primary:
            result = self._tensor_answer(question)
            if result is not None:
                return result
        return self.state.answer(question)
