"""Frozen-embedding intent router for conditional behavior residuals."""

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .language_training import atomic_save


FORMAT = 'spora-behavior-router-v1'
LABELS = ('general', 'identity', 'time_surface', 'numbered_list')


def embed_text(embedding, tokenizer, text, *, max_tokens=128):
    ids = tokenizer.encode(text, add_special_tokens=False)[:max_tokens]
    if not ids:
        return None
    vector = embedding[torch.tensor(ids, device=embedding.device)].float().mean(0)
    return F.normalize(vector, dim=-1)


class BehaviorRouterModel(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.projection = nn.Linear(width, len(LABELS))

    def forward(self, features):
        return self.projection(F.normalize(features.float(), dim=-1))


@dataclass
class BehaviorRouter:
    model: BehaviorRouterModel
    threshold: float
    margin: float
    embedding_sha256: str

    @classmethod
    def load(cls, path):
        payload = torch.load(path, map_location='cpu', weights_only=True)
        if payload.get('format') != FORMAT or tuple(payload.get('labels', ())) != LABELS:
            raise ValueError('Invalid behavior router')
        width = payload['state']['projection.weight'].shape[1]
        model = BehaviorRouterModel(width)
        model.load_state_dict(payload['state'])
        model.eval().requires_grad_(False)
        return cls(
            model=model,
            threshold=float(payload['threshold']),
            margin=float(payload['margin']),
            embedding_sha256=payload['embedding_sha256'],
        )

    def probabilities(self, embedding, tokenizer, text):
        vector = embed_text(embedding, tokenizer, text)
        if vector is None:
            return None
        with torch.no_grad():
            return self.model(vector[None].to(self.model.projection.weight.device)).softmax(-1)[0].cpu()

    def route(self, embedding, tokenizer, text):
        probabilities = self.probabilities(embedding, tokenizer, text)
        if probabilities is None:
            return None
        values, indices = probabilities.topk(2)
        if float(values[0]) < self.threshold or float(values[0] - values[1]) < self.margin:
            return None
        label = LABELS[int(indices[0])]
        return None if label == 'general' else label


def save_behavior_router(path, model, *, threshold, margin, embedding_sha256):
    if not 0 < threshold <= 1 or not 0 <= margin <= 1:
        raise ValueError('Invalid behavior router thresholds')
    atomic_save({
        'format': FORMAT,
        'labels': LABELS,
        'threshold': float(threshold),
        'margin': float(margin),
        'embedding_sha256': embedding_sha256,
        'state': {name: value.detach().cpu() for name, value in model.state_dict().items()},
    }, path)
