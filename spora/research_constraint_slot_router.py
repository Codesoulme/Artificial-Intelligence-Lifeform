"""Factorized action/family routers for constraint-edit fallback."""

from dataclasses import dataclass
import re

import torch
from torch import nn

from .language_training import atomic_save
from .research_behavior_router import blend_probabilities, router_features


ACTION_LABELS = ('general', 'add', 'amend', 'revoke')
FAMILY_LABELS = (
    'general', 'numbered', 'max_chars', 'forbidden',
    'contains', 'ends', 'no_punctuation',
)
FORMAT = 'spora-constraint-slot-router-v1'


def reconcile_action(text, predicted):
    if re.search(r'取消|撤回|撤销|不用|不再|去掉|恢复', text):
        return 'revoke'
    if re.search(r'改成|改为|换成|调整|更新为|从.+到|收紧到|降到|升高到', text):
        return 'amend'
    if re.search(
        r'(?:用|分成|列成|给我|保留|按).*(?:条|项|编号|要点)|'
        r'最多|不超过|控制在|必须|记得|结尾|最后.*写|'
        r'不要出现|禁止使用|禁用词是',
        text,
    ):
        return 'add'
    return predicted


def reconcile_family(text, predicted):
    if re.search(r'字数|长度|字以内|个字|最多.*字|不超过.*字|控制在.*字', text):
        return 'max_chars'
    if re.search(
        r'禁用词|禁止词|不要出现|禁止使用|不能有|不能出现|避免.*词|那个词',
        text,
    ):
        return 'forbidden'
    if re.search(r'必须包含|必须提到|必须出现|一定要有|记得出现', text):
        return 'contains'
    if re.search(r'编号|要点|事项', text):
        return 'numbered'
    if re.search(r'结尾|最后.*写|收尾', text):
        return 'ends'
    if '标点' in text:
        return 'no_punctuation'
    return predicted


def extract_slot_value(text, family, action=None):
    if family == 'no_punctuation':
        return True
    if family in ('numbered', 'max_chars'):
        from .research_constraint_parser import number_value
        matches = re.findall(
            r'([零〇一二两三四五六七八九十百千\d]+)\s*个?\s*(?:条|项|点|个字|字|要点)',
            text,
        )
        if not matches and family == 'max_chars':
            matches = re.findall(r'[零〇一二两三四五六七八九十百千\d]+', text)
        if not matches:
            return None
        selected = matches[-1] if action == 'amend' and len(matches) > 1 else matches[0]
        return number_value(selected)
    if family in ('forbidden', 'contains', 'ends'):
        values = re.findall(r'[“"]([^”"]+)[”"]', text)
        return values[-1] if values else None
    return None


def apply_slot_edit(text, state, action, family):
    if action == 'general' or family == 'general':
        return False
    state_family = {
        'numbered': 'numbered_items',
        'forbidden': 'forbidden_word',
        'contains': 'contains_phrase',
        'ends': 'ends_with',
    }.get(family, family)
    if action == 'revoke':
        if state_family not in state.active:
            return False
        state.revoke(state_family)
        return True
    value = extract_slot_value(text, family, action)
    if value is None:
        return False
    if state_family in state.active:
        if state.active[state_family] == value:
            return False
        state.amend(state_family, value)
    else:
        state.add(state_family, value)
    return True


def split_operation_label(label):
    if label == 'general':
        return 'general', 'general'
    family, action = label.rsplit('_', 1)
    family = {
        'numbered': 'numbered',
        'max_chars': 'max_chars',
        'forbidden': 'forbidden',
        'contains': 'contains',
        'ends': 'ends',
        'no_punctuation': 'no_punctuation',
    }[family]
    return action, family


class SlotModel(nn.Module):
    def __init__(self, width, labels):
        super().__init__()
        self.projection = nn.Linear(width, len(labels))
        self.labels = labels

    def forward(self, features):
        return self.projection(nn.functional.normalize(features.float(), dim=-1))


@dataclass
class SlotRouter:
    model: SlotModel
    labels: tuple
    thresholds: tuple
    margins: tuple
    embedding_sha256: str
    exemplar_features: torch.Tensor
    exemplar_labels: torch.Tensor
    exemplar_weight: float
    exemplar_k: int
    exemplar_temperature: float
    feature_bins: int

    @classmethod
    def load(cls, path, labels):
        payload = torch.load(path, map_location='cpu', weights_only=True)
        if payload.get('format') != FORMAT or tuple(payload.get('labels', ())) != tuple(labels):
            raise ValueError('Invalid constraint slot router')
        width = payload['state']['projection.weight'].shape[1]
        model = SlotModel(width, tuple(labels))
        model.load_state_dict(payload['state'])
        model.eval().requires_grad_(False)
        return cls(
            model=model,
            labels=tuple(labels),
            thresholds=tuple(payload['thresholds']),
            margins=tuple(payload['margins']),
            embedding_sha256=payload['embedding_sha256'],
            exemplar_features=payload['exemplar_features'],
            exemplar_labels=payload['exemplar_labels'],
            exemplar_weight=float(payload['exemplar_weight']),
            exemplar_k=int(payload['exemplar_k']),
            exemplar_temperature=float(payload['exemplar_temperature']),
            feature_bins=int(payload['feature_bins']),
        )

    def probabilities(self, embedding, tokenizer, text):
        vector = router_features(embedding, tokenizer, text, bins=self.feature_bins)
        if vector is None:
            return None
        with torch.no_grad():
            vector = vector.float().cpu()
            linear = self.model(vector[None]).softmax(-1)
            similarities = vector[None] @ self.exemplar_features.T
            values, indices = similarities.topk(min(self.exemplar_k, similarities.shape[1]), dim=-1)
            exemplar_labels = self.exemplar_labels[indices]
            scores = torch.zeros(
                (1, len(self.labels)),
                dtype=vector.dtype,
                device=vector.device,
            )
            weights = torch.exp(
                (values - values.max(dim=-1, keepdim=True).values) / self.exemplar_temperature
            )
            for row in range(1):
                scores[row].scatter_add_(0, exemplar_labels[row], weights[row])
            exemplars = scores / scores.sum(dim=-1, keepdim=True)
            return blend_probabilities(
                linear,
                exemplars,
                exemplar_weight=self.exemplar_weight,
            )[0]

    def route(self, embedding, tokenizer, text):
        probabilities = self.probabilities(embedding, tokenizer, text)
        if probabilities is None:
            return 'general'
        values, indices = probabilities.topk(2)
        index = int(indices[0])
        if (
            index == 0
            or float(values[0]) < self.thresholds[index]
            or float(values[0] - values[1]) < self.margins[index]
        ):
            return 'general'
        return self.labels[index]


def save_slot_router(path, model, labels, *, thresholds, margins, embedding_sha256,
                     exemplar_features, exemplar_labels, exemplar_weight,
                     exemplar_k, exemplar_temperature, feature_bins):
    atomic_save({
        'format': FORMAT,
        'labels': tuple(labels),
        'thresholds': tuple(float(value) for value in thresholds),
        'margins': tuple(float(value) for value in margins),
        'embedding_sha256': embedding_sha256,
        'exemplar_features': exemplar_features,
        'exemplar_labels': exemplar_labels,
        'exemplar_weight': float(exemplar_weight),
        'exemplar_k': int(exemplar_k),
        'exemplar_temperature': float(exemplar_temperature),
        'feature_bins': int(feature_bins),
        'state': {name: value.detach().cpu() for name, value in model.state_dict().items()},
    }, path)
