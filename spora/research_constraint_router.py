"""Conditional expert router for typed constraint-state dialogue."""

from dataclasses import dataclass
from contextlib import contextmanager
from pathlib import Path

import torch
from torch import nn

from .language_training import atomic_save
from .research_behavior_router import (
    blend_probabilities,
    router_features,
)


FORMAT = 'spora-constraint-router-v1'
LABELS = ('general', 'constraint_state')


class ConstraintRouterModel(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.projection = nn.Linear(width, len(LABELS))

    def forward(self, features):
        return self.projection(nn.functional.normalize(features.float(), dim=-1))


def constraint_exemplar_probabilities(features, exemplar_features, exemplar_labels,
                                      *, k=1, temperature=.08):
    if exemplar_features is None or exemplar_labels is None:
        return None
    if features.shape[1] != exemplar_features.shape[1]:
        raise ValueError('Constraint exemplar feature dimensions do not match')
    similarities = features @ exemplar_features.T
    count = min(k, similarities.shape[1])
    values, indices = similarities.topk(count, dim=-1)
    labels = exemplar_labels[indices]
    scores = torch.zeros(
        (features.shape[0], len(LABELS)),
        dtype=features.dtype,
        device=features.device,
    )
    weights = torch.exp((values - values.max(dim=-1, keepdim=True).values) / temperature)
    for row in range(features.shape[0]):
        scores[row].scatter_add_(0, labels[row], weights[row])
    return scores / scores.sum(dim=-1, keepdim=True).clamp_min(
        torch.finfo(scores.dtype).tiny
    )


@dataclass
class ConstraintExpertRouter:
    model: ConstraintRouterModel
    threshold: float
    margin: float
    embedding_sha256: str
    exemplar_features: torch.Tensor = None
    exemplar_labels: torch.Tensor = None
    exemplar_weight: float = 0.
    exemplar_k: int = 1
    exemplar_temperature: float = .08
    feature_bins: int = 256

    @classmethod
    def load(cls, path):
        payload = torch.load(path, map_location='cpu', weights_only=True)
        if payload.get('format') != FORMAT or tuple(payload.get('labels', ())) != LABELS:
            raise ValueError('Invalid constraint router')
        width = payload['state']['projection.weight'].shape[1]
        model = ConstraintRouterModel(width)
        model.load_state_dict(payload['state'])
        model.eval().requires_grad_(False)
        exemplar_features = payload.get('exemplar_features')
        exemplar_labels = payload.get('exemplar_labels')
        if exemplar_features is not None:
            exemplar_features = exemplar_features.float().cpu()
        if exemplar_labels is not None:
            exemplar_labels = exemplar_labels.long().cpu()
        return cls(
            model=model,
            threshold=float(payload['threshold']),
            margin=float(payload['margin']),
            embedding_sha256=payload['embedding_sha256'],
            exemplar_features=exemplar_features,
            exemplar_labels=exemplar_labels,
            exemplar_weight=float(payload.get('exemplar_weight', 0.)),
            exemplar_k=int(payload.get('exemplar_k', 1)),
            exemplar_temperature=float(payload.get('exemplar_temperature', .08)),
            feature_bins=int(payload.get('feature_bins', 0)),
        )

    def probabilities(self, embedding, tokenizer, text):
        vector = router_features(embedding, tokenizer, text, bins=self.feature_bins)
        if vector is None:
            return None
        with torch.no_grad():
            vector = vector.float().cpu()
            linear = self.model(vector[None]).softmax(-1)
            exemplars = constraint_exemplar_probabilities(
                vector[None],
                self.exemplar_features,
                self.exemplar_labels,
                k=self.exemplar_k,
                temperature=self.exemplar_temperature,
            )
            return blend_probabilities(
                linear,
                exemplars,
                exemplar_weight=self.exemplar_weight,
            )[0]

    def route(self, embedding, tokenizer, text):
        probabilities = self.probabilities(embedding, tokenizer, text)
        if probabilities is None:
            return None
        values, indices = probabilities.topk(2)
        if (float(values[0]) < self.threshold
                or float(values[0] - values[1]) < self.margin
                or int(indices[0]) == 0):
            return None
        return 'constraint_state'


def save_constraint_router(path, model, *, threshold, margin, embedding_sha256,
                           exemplar_features=None, exemplar_labels=None,
                           exemplar_weight=0., exemplar_k=1,
                           exemplar_temperature=.08, feature_bins=256):
    if not 0 < threshold <= 1 or not 0 <= margin <= 1:
        raise ValueError('Invalid constraint-router threshold or margin')
    atomic_save({
        'format': FORMAT,
        'labels': LABELS,
        'threshold': float(threshold),
        'margin': float(margin),
        'embedding_sha256': embedding_sha256,
        'exemplar_features': exemplar_features,
        'exemplar_labels': exemplar_labels,
        'exemplar_weight': float(exemplar_weight),
        'exemplar_k': int(exemplar_k),
        'exemplar_temperature': float(exemplar_temperature),
        'feature_bins': int(feature_bins),
        'state': {name: value.detach().cpu() for name, value in model.state_dict().items()},
    }, path)


@contextmanager
def using_constraint_expert(blocks, expert_weights, enabled):
    """Toggle only the low-rank up projection; zero output recovers the parent."""
    with torch.no_grad():
        for index, block in blocks.items():
            if enabled:
                block.up.weight.copy_(expert_weights[index])
            else:
                block.up.weight.zero_()
    try:
        yield
    finally:
        with torch.no_grad():
            for block in blocks.values():
                block.up.weight.zero_()
