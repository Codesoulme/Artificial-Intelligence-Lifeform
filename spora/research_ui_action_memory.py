"""Offline, provenance-preserving action recall for a verified ledger prefix."""

from dataclasses import dataclass
from difflib import SequenceMatcher

import torch


@dataclass(frozen=True)
class Example:
    phrase: str
    label: str
    sources: tuple[int, ...]


@dataclass(frozen=True)
class Decision:
    label: str
    example: str
    sources: tuple[int, ...]


class ActionMemory:
    """A snapshot, not a live reader. Rebuild it when the verified prefix changes."""

    def __init__(self, catalog, observations, active):
        self.catalog = tuple(catalog)
        if not self.catalog or len(set(self.catalog)) != len(self.catalog):
            raise ValueError('Invalid catalog')
        if len(set(active)) != len(active) or any(
                type(i) is not int or i < 0 or i not in observations for i in active):
            raise ValueError('Invalid feedback references')
        evidence = {}
        for i in active:
            for phrase, label in observations[i]:
                if not isinstance(phrase, str) or not phrase.strip() or label not in self.catalog:
                    raise ValueError('Invalid feedback example')
                evidence.setdefault(phrase, {}).setdefault(label, set()).add(i)
        self.conflicts = {p for p, labels in evidence.items() if len(labels) > 1}
        self.examples = tuple(Example(p, label, tuple(sorted(ids)))
                              for p, labels in sorted(evidence.items()) if p not in self.conflicts
                              for label, ids in labels.items())

    def recall(self, phrase, method, vectors=None):
        if method not in ('exact', 'lexical', 'cosine'):
            raise ValueError('Invalid recall method')
        if not self.examples or phrase in self.conflicts or not phrase.strip():
            return None
        for e in self.examples:
            if phrase == e.phrase:
                return Decision(e.label, e.phrase, e.sources)
        if method == 'exact':
            return None
        # A missing class would make the nearest remaining action win by default.
        if {e.label for e in self.examples} != set(self.catalog):
            return None
        if method == 'cosine':
            batch = torch.stack([vectors[phrase]] + [vectors[e.phrase] for e in self.examples]).double()
            norms = batch.norm(dim=1, keepdim=True)
            if batch.ndim != 2 or not torch.isfinite(batch).all() or not (norms > 0).all():
                raise ValueError('Invalid recall vectors')
            unit = batch / norms
            scores = (unit[1:] @ unit[0]).tolist()
        else:
            scores = [SequenceMatcher(None, phrase, e.phrase, autojunk=False).ratio()
                      for e in self.examples]
        top = max(scores)
        winners = [e for e, score in zip(self.examples, scores, strict=True) if top - score <= 1e-12]
        if top <= 0 or len({e.label for e in winners}) != 1:
            return None
        e = winners[0]
        return Decision(e.label, e.phrase, e.sources)

    def ordered(self, phrases, method, vectors=None):
        if not phrases:
            return None
        choices = [self.recall(p, method, vectors) for p in phrases]
        if any(c is None for c in choices) or len({c.label for c in choices}) != len(choices):
            return None
        return choices
