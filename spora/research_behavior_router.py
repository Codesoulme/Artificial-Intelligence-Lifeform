"""Frozen-embedding intent router for conditional behavior residuals."""

from dataclasses import dataclass
import hashlib
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .language_training import atomic_save


FORMAT = 'spora-behavior-router-v1'
LABELS = ('general', 'identity', 'time_surface', 'numbered_list', 'adverse_plan')
FEATURE_FORMAT = 'embedding-mean-char3-hash-v1'


def embed_text(embedding, tokenizer, text, *, max_tokens=128):
    ids = tokenizer.encode(text, add_special_tokens=False)[:max_tokens]
    if not ids:
        return None
    vector = embedding[torch.tensor(ids, device=embedding.device)].float().mean(0)
    return F.normalize(vector, dim=-1)


def ngram_features(text, bins=256):
    if type(bins) is not int or bins < 0:
        raise ValueError('Invalid n-gram feature bins')
    if bins == 0:
        return None
    vector = torch.zeros(bins)
    normalized = ''.join(character for character in text.lower() if not character.isspace())
    if not normalized:
        return vector
    for width in (1, 2, 3):
        for start in range(max(0, len(normalized) - width + 1)):
            token = normalized[start:start + width]
            digest = hashlib.blake2b(token.encode('utf-8'), digest_size=8).digest()
            index = int.from_bytes(digest, 'big') % bins
            vector[index] += 1. / width
    return F.normalize(vector, dim=-1)


def router_features(embedding, tokenizer, text, *, bins=256):
    semantic = embed_text(embedding, tokenizer, text)
    if semantic is None:
        return None
    lexical = ngram_features(text, bins)
    if lexical is None:
        return semantic
    return F.normalize(torch.cat((semantic.cpu(), lexical)), dim=-1)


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
    feature_bins: int = 0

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
            feature_bins=int(payload.get('feature_bins', 0)),
        )

    def probabilities(self, embedding, tokenizer, text):
        vector = router_features(
            embedding, tokenizer, text, bins=self.feature_bins,
        )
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


def save_behavior_router(path, model, *, threshold, margin, embedding_sha256,
                         feature_bins=256):
    if not 0 < threshold <= 1 or not 0 <= margin <= 1:
        raise ValueError('Invalid behavior router thresholds')
    atomic_save({
        'format': FORMAT,
        'labels': LABELS,
        'threshold': float(threshold),
        'margin': float(margin),
        'embedding_sha256': embedding_sha256,
        'feature_format': FEATURE_FORMAT,
        'feature_bins': feature_bins,
        'state': {name: value.detach().cpu() for name, value in model.state_dict().items()},
    }, path)
