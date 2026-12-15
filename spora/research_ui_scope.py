"""Route between scoped and shared action readouts using observed history dependence."""

from dataclasses import dataclass

import torch

from .research_ui_pointers import _linear


@dataclass(frozen=True)
class ScopeReadout:
    weight: torch.Tensor
    bias: torch.Tensor

    @classmethod
    def fit(cls, features, targets):
        if (features.ndim != 2 or not features.numel() or not features.is_floating_point()
                or len(targets) != len(features)
                or not torch.isfinite(features).all() or set(targets) != {-1, 1}
                or any(type(t) is not int for t in targets)):
            raise ValueError('Expected verified two-sided scope examples')
        return cls(*_linear(features, torch.tensor(targets)))

    def sign(self, vector):
        if vector.ndim != 1 or vector.shape != self.weight.shape:
            raise ValueError('Unexpected scope feature')
        value = vector.double() @ self.weight + self.bias
        if not torch.isfinite(value):
            raise ValueError('Invalid scope score')
        return 1 if value > 0 else -1 if value < 0 else 0


def fit_routers(observations, vectors):
    """If both histories led to the same confirmed action, history was not needed."""
    pairs = {}
    for text, previous, choice in observations:
        if (type(previous) is not int or type(choice) is not int or previous not in (0, 1)
                or choice not in (0, 1) or previous in pairs.setdefault(text, {})):
            raise ValueError('Invalid scope observation')
        pairs[text][previous] = choice
    if any(set(pair) != {0, 1} for pair in pairs.values()):
        raise ValueError('Incomplete contrast')
    keys = sorted(pairs)
    targets = [1 if pairs[k][0] != pairs[k][1] else -1 for k in keys]
    if set(targets) != {-1, 1}:
        raise ValueError('Missing dependence contrast')
    dependence = ScopeReadout.fit(torch.stack([vectors[k] for k in keys]), targets)
    relative = [k for k in keys if pairs[k][0] != pairs[k][1]]
    change = ScopeReadout.fit(torch.stack([vectors[k] for k in relative]),
                              [1 if pairs[k][0] == 1 else -1 for k in relative])
    return dependence, change


class ScopedActions:
    """A snapshot tied to one verified feedback bank and its ledger head."""

    def __init__(self, model, store, vectors, routers):
        # The shared fit uses raw magnitudes, so normalized bank keys alone cannot authenticate it.
        model.refresh(store, vectors)
        self.model = model
        self.head = model.head
        self.router, self.change = routers
        candidates = {}
        excluded = {question for _, question in model.blocked}
        for examples in model.examples.values():
            for sample in examples:
                candidates.setdefault(sample.question, set()).add(sample.target)
        # Never turn two opposite observations into a universal preference.
        self.shared = {}
        for method in ('pooled', 'routed'):
            keys = sorted(q for q, labels in candidates.items()
                          if len(labels) == 1 and q not in excluded
                          and (method == 'pooled' or self.router.sign(vectors[q]) < 0))
            y = [1 if next(iter(candidates[q])) == model.effects[0] else -1 for q in keys]
            self.shared[method] = (ScopeReadout.fit(torch.stack([vectors[q] for q in keys]), y)
                                   if len(set(y)) == 2 else None)

    def choose(self, previous, question, vector, method='routed'):
        if method not in ('local', 'pooled', 'routed', 'transfer'):
            raise ValueError('Unknown action method')
        if self.head != self.model.head:
            raise ValueError('Stale scope model')
        base = self.model.choose(previous, question, vector)
        if (base is None or method == 'local'
                or any(e.question == question for e in self.model.examples[previous])):
            return base
        if method in ('routed', 'transfer'):
            route = self.router.sign(vector)
            if route == 0:
                return None
            if route > 0:
                if method == 'routed':
                    return base
                switch = self.change.sign(vector)
                if not switch:
                    return None
                index = self.model.effects.index(previous)
                return self.model.effects[1-index] if switch > 0 else previous
            method = 'routed'
        shared = self.shared[method]
        if shared is None:
            return base
        decision = shared.sign(vector)
        return self.model.effects[0 if decision > 0 else 1] if decision else None
