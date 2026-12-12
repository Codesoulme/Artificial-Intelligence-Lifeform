"""Frozen-feature router for exact state response templates."""

from dataclasses import dataclass
import json
from pathlib import Path

import torch
from torch import nn

from .language_training import atomic_save
from .research_behavior_router import router_features


FORMAT = 'spora-state-template-router-v1'
LABELS = ('location_current', 'location_origin', 'role_summary', 'purchase_final')


class StateTemplateRouterModel(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.projection = nn.Linear(width, len(LABELS))

    def forward(self, features):
        return self.projection(nn.functional.normalize(features.float(), dim=-1))


@dataclass
class StateTemplateRouter:
    model: StateTemplateRouterModel
    threshold: float
    margin: float
    feature_bins: int = 256

    @classmethod
    def load(cls, path):
        payload = torch.load(path, map_location='cpu', weights_only=True)
        if (
            payload.get('format') != FORMAT
            or tuple(payload.get('labels', ())) != LABELS
        ):
            raise ValueError('Invalid state-template router')
        width = payload['state']['projection.weight'].shape[1]
        model = StateTemplateRouterModel(width)
        model.load_state_dict(payload['state'])
        model.eval().requires_grad_(False)
        return cls(
            model=model,
            threshold=float(payload['threshold']),
            margin=float(payload['margin']),
            feature_bins=int(payload.get('feature_bins', 256)),
        )

    def probabilities(self, embedding, tokenizer, text):
        vector = router_features(
            embedding,
            tokenizer,
            text,
            bins=self.feature_bins,
        )
        if vector is None:
            return None
        with torch.no_grad():
            return self.model(vector[None].float()).softmax(-1)[0].cpu()

    def route(self, embedding, tokenizer, text):
        probabilities = self.probabilities(embedding, tokenizer, text)
        if probabilities is None:
            return None
        values, indices = probabilities.topk(2)
        if (
            float(values[0]) < self.threshold
            or float(values[0] - values[1]) < self.margin
        ):
            return None
        return LABELS[int(indices[0])]


def save_state_template_router(path, model, *, threshold, margin, feature_bins=256):
    if not 0 < threshold <= 1 or not 0 <= margin <= 1:
        raise ValueError('Invalid state-template router thresholds')
    atomic_save({
        'format': FORMAT,
        'labels': LABELS,
        'threshold': float(threshold),
        'margin': float(margin),
        'feature_bins': int(feature_bins),
        'state': {
            name: value.detach().cpu()
            for name, value in model.state_dict().items()
        },
    }, path)


def state_template_label(text):
    question = text.split('[QUESTION]', 1)[1] if '[QUESTION]' in text else text
    if '回哪里找' in question or '最开始' in question:
        return 'location_origin'
    if '在哪' in question or '什么地方' in question:
        return 'location_current'
    if '谁负责' in question or '角色分工' in question or '分工' in question:
        return 'role_summary'
    if '最终' in question or '最后购买' in question:
        return 'purchase_final'
    return None


def load_labelled_examples(path):
    payload = json.loads(Path(path).read_text(encoding='utf-8'))
    rows = []
    for example in payload['examples']:
        text = example['messages'][0]['content']
        label = state_template_label(text)
        if label is not None:
            rows.append((text, label))
    return rows
