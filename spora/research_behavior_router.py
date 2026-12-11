"""Frozen-embedding intent router for conditional behavior residuals."""

from dataclasses import dataclass
import hashlib
from pathlib import Path
from statistics import median

import torch
from torch import nn
from torch.nn import functional as F

from .language_training import atomic_save


FORMAT = 'spora-behavior-router-v2'
LEGACY_FORMAT = 'spora-behavior-router-v1'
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


def _label_values(value, name):
    if isinstance(value, (int, float)):
        return (float(value),) * len(LABELS)
    values = tuple(float(item) for item in value)
    if len(values) != len(LABELS):
        raise ValueError(f'{name} must contain one value per label')
    return values


def route_outputs(probabilities, *, threshold=None, margin=None,
                  thresholds=None, margins=None):
    threshold_values = _label_values(
        threshold if thresholds is None else thresholds,
        'thresholds',
    )
    margin_values = _label_values(
        margin if margins is None else margins,
        'margins',
    )
    values, indices = probabilities.topk(2, dim=-1)
    outputs = []
    for index in range(probabilities.shape[0]):
        label_index = int(indices[index, 0])
        threshold = threshold_values[label_index]
        margin = margin_values[label_index]
        if (
            float(values[index, 0]) < threshold
            or float(values[index, 0] - values[index, 1]) < margin
        ):
            outputs.append(None)
            continue
        label = LABELS[label_index]
        outputs.append(None if label == 'general' else label)
    return outputs


def routing_metrics(outputs, expected):
    if len(outputs) != len(expected):
        raise ValueError('Routing outputs and expected labels differ in length')
    normalized = [None if label == 'general' else label for label in expected]
    misses = []
    special_total = 0
    special_correct = 0
    general_total = 0
    false_activations = 0
    for text_index, (actual, target) in enumerate(zip(outputs, normalized, strict=True)):
        if target is None:
            general_total += 1
            false_activations += actual is not None
        else:
            special_total += 1
            special_correct += actual == target
        if actual != target:
            misses.append({'index': text_index, 'expected': target, 'actual': actual})
    total = len(normalized)
    return {
        'passed': total - len(misses),
        'total': total,
        'special_correct': special_correct,
        'special_total': special_total,
        'special_recall': special_correct / special_total if special_total else 0.,
        'false_activations': false_activations,
        'general_total': general_total,
        'false_activation_rate': (
            false_activations / general_total if general_total else 0.
        ),
        'misses': misses,
    }


def exemplar_probabilities(features, exemplar_features, exemplar_labels,
                           *, k=1, temperature=.08):
    if exemplar_features is None or exemplar_labels is None:
        return None
    if features.shape[1] != exemplar_features.shape[1]:
        raise ValueError('Exemplar feature dimensions do not match')
    if len(exemplar_features) != len(exemplar_labels):
        raise ValueError('Exemplar features and labels differ in length')
    if k < 1 or temperature <= 0:
        raise ValueError('Invalid exemplar router settings')
    similarities = features @ exemplar_features.T
    count = min(k, similarities.shape[1])
    values, indices = similarities.topk(count, dim=-1)
    labels = exemplar_labels[indices]
    scores = torch.zeros(
        (features.shape[0], len(LABELS)),
        dtype=features.dtype,
        device=features.device,
    )
    weights = torch.exp(
        (values - values.max(dim=-1, keepdim=True).values) / temperature
    )
    for row in range(features.shape[0]):
        scores[row].scatter_add_(0, labels[row], weights[row])
    totals = scores.sum(dim=-1, keepdim=True)
    return scores / totals.clamp_min(torch.finfo(scores.dtype).tiny)


def blend_probabilities(linear, exemplars, *, exemplar_weight):
    if not 0 <= exemplar_weight <= 1:
        raise ValueError('Invalid exemplar weight')
    if exemplars is None or exemplar_weight == 0:
        return linear
    return (1 - exemplar_weight) * linear + exemplar_weight * exemplars


def select_routing_thresholds(probabilities, expected, *, max_false_activation):
    if not 0 <= max_false_activation <= 1:
        raise ValueError('Invalid false-activation budget')
    normalized = [None if label == 'general' else label for label in expected]
    general_total = sum(label is None for label in normalized)
    allowed_false = int(max_false_activation * general_total + 1e-12)
    candidates = []
    for threshold_step in range(35, 96, 5):
        threshold = threshold_step / 100
        for margin_step in range(0, 61, 5):
            margin = margin_step / 100
            metrics = routing_metrics(
                route_outputs(
                    probabilities,
                    threshold=threshold,
                    margin=margin,
                ),
                expected,
            )
            feasible = metrics['false_activations'] <= allowed_false
            key = (
                feasible,
                metrics['special_correct'] if feasible else -metrics['false_activation_rate'],
                metrics['passed'],
                -metrics['false_activation_rate'],
            )
            candidates.append((key, threshold, margin, metrics))
    if not candidates:
        raise ValueError('No routing calibration candidates')
    best_key = max(candidate[0] for candidate in candidates)
    tied = [candidate for candidate in candidates if candidate[0] == best_key]
    center_threshold = median(candidate[1] for candidate in tied)
    center_margin = median(candidate[2] for candidate in tied)
    best = min(
        tied,
        key=lambda candidate: (
            abs(candidate[1] - center_threshold),
            abs(candidate[2] - center_margin),
            candidate[1],
            candidate[2],
        ),
    )
    threshold = best[1]
    margin = best[2]
    thresholds = (threshold,) * len(LABELS)
    margins = (margin,) * len(LABELS)
    return thresholds, margins, best[3]


@dataclass
class BehaviorRouter:
    model: BehaviorRouterModel
    threshold: float
    margin: float
    embedding_sha256: str
    thresholds: tuple
    margins: tuple
    exemplar_features: torch.Tensor = None
    exemplar_labels: torch.Tensor = None
    exemplar_weight: float = 0.
    exemplar_k: int = 1
    exemplar_temperature: float = .08
    feature_bins: int = 0

    @classmethod
    def load(cls, path):
        payload = torch.load(path, map_location='cpu', weights_only=True)
        if (
            payload.get('format') not in (FORMAT, LEGACY_FORMAT)
            or tuple(payload.get('labels', ())) != LABELS
        ):
            raise ValueError('Invalid behavior router')
        width = payload['state']['projection.weight'].shape[1]
        model = BehaviorRouterModel(width)
        model.load_state_dict(payload['state'])
        model.eval().requires_grad_(False)
        threshold = float(payload['threshold'])
        margin = float(payload['margin'])
        thresholds = tuple(
            float(value)
            for value in payload.get('thresholds', (threshold,) * len(LABELS))
        )
        margins = tuple(
            float(value)
            for value in payload.get('margins', (margin,) * len(LABELS))
        )
        if len(thresholds) != len(LABELS) or len(margins) != len(LABELS):
            raise ValueError('Invalid per-label behavior thresholds')
        exemplar_features = payload.get('exemplar_features')
        exemplar_labels = payload.get('exemplar_labels')
        exemplar_weight = float(payload.get('exemplar_weight', 0.))
        exemplar_k = int(payload.get('exemplar_k', 1))
        exemplar_temperature = float(payload.get('exemplar_temperature', .08))
        if exemplar_features is not None:
            exemplar_features = exemplar_features.float().cpu()
        if exemplar_labels is not None:
            exemplar_labels = exemplar_labels.long().cpu()
        if exemplar_weight:
            if exemplar_features is None or exemplar_labels is None:
                raise ValueError('Missing exemplar router state')
            if exemplar_features.shape[0] != exemplar_labels.shape[0]:
                raise ValueError('Exemplar router state is misaligned')
            if exemplar_features.shape[1] != width:
                raise ValueError('Exemplar feature width does not match router')
        return cls(
            model=model,
            threshold=threshold,
            margin=margin,
            embedding_sha256=payload['embedding_sha256'],
            thresholds=thresholds,
            margins=margins,
            exemplar_features=exemplar_features,
            exemplar_labels=exemplar_labels,
            exemplar_weight=exemplar_weight,
            exemplar_k=exemplar_k,
            exemplar_temperature=exemplar_temperature,
            feature_bins=int(payload.get('feature_bins', 0)),
        )

    def probabilities(self, embedding, tokenizer, text):
        vector = router_features(
            embedding, tokenizer, text, bins=self.feature_bins,
        )
        if vector is None:
            return None
        with torch.no_grad():
            vector = vector.float().cpu()
            linear = self.model(
                vector[None].to(self.model.projection.weight.device)
            ).softmax(-1)[0].cpu()
            exemplars = exemplar_probabilities(
                vector[None],
                self.exemplar_features,
                self.exemplar_labels,
                k=self.exemplar_k,
                temperature=self.exemplar_temperature,
            )
            return blend_probabilities(
                linear[None],
                exemplars,
                exemplar_weight=self.exemplar_weight,
            )[0]

    def route(self, embedding, tokenizer, text):
        probabilities = self.probabilities(embedding, tokenizer, text)
        if probabilities is None:
            return None
        return route_outputs(
            probabilities[None],
            thresholds=self.thresholds,
            margins=self.margins,
        )[0]


def save_behavior_router(path, model, *, threshold, margin, embedding_sha256,
                         thresholds=None, margins=None, exemplar_features=None,
                         exemplar_labels=None, exemplar_weight=0., exemplar_k=1,
                         exemplar_temperature=.08, feature_bins=256):
    if not 0 < threshold <= 1 or not 0 <= margin <= 1:
        raise ValueError('Invalid behavior router thresholds')
    threshold_values = _label_values(
        threshold if thresholds is None else thresholds,
        'thresholds',
    )
    margin_values = _label_values(
        margin if margins is None else margins,
        'margins',
    )
    if any(not 0 < value <= 1 for value in threshold_values):
        raise ValueError('Invalid per-label behavior thresholds')
    if any(not 0 <= value <= 1 for value in margin_values):
        raise ValueError('Invalid per-label behavior margins')
    if not 0 <= exemplar_weight <= 1 or exemplar_k < 1 or exemplar_temperature <= 0:
        raise ValueError('Invalid exemplar router settings')
    saved_features = None
    saved_labels = None
    if exemplar_weight:
        if exemplar_features is None or exemplar_labels is None:
            raise ValueError('Missing exemplar router state')
        saved_features = exemplar_features.detach().float().cpu()
        saved_labels = exemplar_labels.detach().long().cpu()
        if saved_features.shape[0] != saved_labels.shape[0]:
            raise ValueError('Exemplar router state is misaligned')
        if saved_features.shape[1] != model.projection.weight.shape[1]:
            raise ValueError('Exemplar feature width does not match router')
    atomic_save({
        'format': FORMAT,
        'labels': LABELS,
        'threshold': float(threshold),
        'margin': float(margin),
        'thresholds': threshold_values,
        'margins': margin_values,
        'exemplar_features': saved_features,
        'exemplar_labels': saved_labels,
        'exemplar_weight': float(exemplar_weight),
        'exemplar_k': int(exemplar_k),
        'exemplar_temperature': float(exemplar_temperature),
        'embedding_sha256': embedding_sha256,
        'feature_format': FEATURE_FORMAT,
        'feature_bins': feature_bins,
        'state': {name: value.detach().cpu() for name, value in model.state_dict().items()},
    }, path)
