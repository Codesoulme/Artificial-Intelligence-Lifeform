"""Small frozen-embedding router for explicit constraint edit operations."""

from dataclasses import dataclass

import torch
from torch import nn

from .language_training import atomic_save
from .research_behavior_router import blend_probabilities, router_features


LABELS = (
    'general',
    'numbered_add',
    'numbered_amend',
    'numbered_revoke',
    'max_chars_add',
    'max_chars_amend',
    'max_chars_revoke',
    'forbidden_add',
    'forbidden_amend',
    'forbidden_revoke',
    'contains_add',
    'ends_add',
    'no_punctuation_add',
    'no_punctuation_revoke',
)
FORMAT = 'spora-constraint-operation-router-v1'


class ConstraintOperationModel(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.projection = nn.Linear(width, len(LABELS))

    def forward(self, features):
        return self.projection(nn.functional.normalize(features.float(), dim=-1))


def operation_exemplar_probabilities(features, exemplar_features, exemplar_labels,
                                     *, k=1, temperature=.05):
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
class ConstraintOperationRouter:
    model: ConstraintOperationModel
    thresholds: tuple
    margins: tuple
    embedding_sha256: str
    exemplar_features: torch.Tensor = None
    exemplar_labels: torch.Tensor = None
    exemplar_weight: float = 0.
    exemplar_k: int = 1
    exemplar_temperature: float = .05
    feature_bins: int = 256

    @classmethod
    def load(cls, path):
        payload = torch.load(path, map_location='cpu', weights_only=True)
        if payload.get('format') != FORMAT or tuple(payload.get('labels', ())) != LABELS:
            raise ValueError('Invalid constraint-operation router')
        width = payload['state']['projection.weight'].shape[1]
        model = ConstraintOperationModel(width)
        model.load_state_dict(payload['state'])
        model.eval().requires_grad_(False)
        return cls(
            model=model,
            thresholds=tuple(payload['thresholds']),
            margins=tuple(payload['margins']),
            embedding_sha256=payload['embedding_sha256'],
            exemplar_features=payload.get('exemplar_features'),
            exemplar_labels=payload.get('exemplar_labels'),
            exemplar_weight=float(payload.get('exemplar_weight', 0.)),
            exemplar_k=int(payload.get('exemplar_k', 1)),
            exemplar_temperature=float(payload.get('exemplar_temperature', .05)),
            feature_bins=int(payload.get('feature_bins', 0)),
        )

    def probabilities(self, embedding, tokenizer, text):
        vector = router_features(embedding, tokenizer, text, bins=self.feature_bins)
        if vector is None:
            return None
        with torch.no_grad():
            vector = vector.float().cpu()
            linear = self.model(vector[None]).softmax(-1)
            exemplars = operation_exemplar_probabilities(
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
        index = int(indices[0])
        if (
            index == 0
            or float(values[0]) < self.thresholds[index]
            or float(values[0] - values[1]) < self.margins[index]
        ):
            return None
        return LABELS[index]


def save_constraint_operation_router(path, model, *, thresholds, margins,
                                     embedding_sha256, exemplar_features,
                                     exemplar_labels, exemplar_weight=0.,
                                     exemplar_k=1, exemplar_temperature=.05,
                                     feature_bins=256):
    if len(thresholds) != len(LABELS) or len(margins) != len(LABELS):
        raise ValueError('Constraint-operation thresholds are misaligned')
    atomic_save({
        'format': FORMAT,
        'labels': LABELS,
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
