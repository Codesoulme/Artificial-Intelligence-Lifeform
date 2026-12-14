"""Hash n-gram provenance question router with a compact linear model."""

from hashlib import blake2b
import json
from pathlib import Path

import torch


def normalize_question(question):
    if not isinstance(question, str) or not question.strip():
        raise ValueError('Question must be nonempty text')
    return ''.join(
        character.lower()
        for character in question
        if character.isalnum()
    )


def hashed_features(question, dimensions=1024, ngram_sizes=(2, 3, 4)):
    if type(dimensions) is not int or dimensions < 8:
        raise ValueError('Feature dimensions must be at least eight')
    text = normalize_question(question)
    features = torch.zeros(dimensions, dtype=torch.float32)
    for size in ngram_sizes:
        if type(size) is not int or size < 1:
            raise ValueError('N-gram sizes must be positive')
        for index in range(max(0, len(text) - size + 1)):
            gram = text[index:index + size]
            digest = blake2b(
                gram.encode('utf-8'),
                digest_size=8,
            ).digest()
            slot = int.from_bytes(digest, 'little') % dimensions
            features[slot] += 1.0
    norm = features.norm()
    return features / norm if norm > 0 else features


class ProvenanceQuestionRouter:
    FORMAT = 'spora-provenance-question-router-v1'

    def __init__(self, weight, bias, dimensions, threshold=0.5):
        if (
            not isinstance(weight, torch.Tensor)
            or weight.ndim != 1
            or weight.numel() != dimensions
            or not isinstance(bias, torch.Tensor)
            or bias.numel() != 1
        ):
            raise ValueError('Router weights are invalid')
        self.weight = weight.detach().float()
        self.bias = bias.detach().float()
        self.dimensions = dimensions
        self.threshold = float(threshold)

    def probability(self, question):
        features = hashed_features(question, self.dimensions)
        return float(
            torch.sigmoid(features @ self.weight + self.bias[0])
        )

    def predict(self, question):
        return self.probability(question) >= self.threshold

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({
                'format': self.FORMAT,
                'dimensions': self.dimensions,
                'threshold': self.threshold,
                'weight': self.weight.tolist(),
                'bias': float(self.bias[0]),
            }) + '\n',
            encoding='utf-8',
        )

    @classmethod
    def load(cls, path):
        payload = json.loads(Path(path).read_text(encoding='utf-8'))
        if (
            not isinstance(payload, dict)
            or payload.get('format') != cls.FORMAT
        ):
            raise ValueError('Unsupported provenance router format')
        return cls(
            torch.tensor(payload['weight'], dtype=torch.float32),
            torch.tensor([payload['bias']], dtype=torch.float32),
            payload['dimensions'],
            payload.get('threshold', 0.5),
        )
