"""Isolated action proposals from paired counterfactual histories, not new experiences."""

import torch

from .research_ui_roles import VIEWS
from .research_ui_scope import ScopeReadout, fit_routers


def split(vector):
    if (vector.ndim != 1 or not vector.numel() or vector.numel() % (2 * len(VIEWS))
            or not vector.is_floating_point() or not torch.isfinite(vector).all()):
        raise ValueError('Invalid paired features')
    first, second = vector.detach().double().reshape(2, len(VIEWS), -1)
    return (first + second) / 2, first - second


def ranker(differences, targets):
    # Swapping the catalog must reverse the score, including in a new domain.
    x = torch.stack(differences)
    head = ScopeReadout.fit(torch.cat([x, -x]), targets + [-y for y in targets])
    return ScopeReadout(head.weight, torch.zeros_like(head.bias))


class PairedActions:
    """Keep both counterfactuals together and invalidate the snapshot on any withdrawal."""

    def __init__(self, model, store, vectors):
        model.refresh(store, vectors)
        self.model = model
        self.head = model.head
        self.readouts = {}
        keys = [{e.question: model.effects.index(e.target) for e in model.examples.get(effect, ())}
                for effect in model.effects]
        self.pairs = {q: (keys[0][q], keys[1][q]) for q in sorted(keys[0].keys() & keys[1].keys())}
        if set(self.pairs.values()) != {(0, 0), (1, 1), (0, 1), (1, 0)}:
            return
        observations = [(q, p, a) for q, choices in self.pairs.items() for p, a in enumerate(choices)]
        data = {q: split(vectors[q]) for q in self.pairs}
        explicit = [q for q, (a, b) in self.pairs.items() if a == b]
        targets = [1 if self.pairs[q][0] == 0 else -1 for q in explicit]
        for i, name in enumerate(VIEWS):
            means = {q: x[i] for q, (x, _) in data.items()}
            dependency, change = fit_routers(observations, means)
            direct = ranker([data[q][1][i] for q in explicit], targets)
            self.readouts[name] = dependency, change, direct

    def _check(self):
        with self.model.store._write_lock():
            if (self.head != self.model.head or not self.model.store.state_path.is_file()
                    or self.head != self.model.store.state.ledger_head_hash):
                raise ValueError('Stale paired feedback')

    def predict(self, vectors, *, hybrid=True):
        """Score unseen requests only. Results are proposals, not authorization to execute."""
        self._check()
        forbidden = {q for _, q in self.model.blocked}
        forbidden.update(e.question for items in self.model.examples.values() for e in items)
        if forbidden.intersection(vectors):
            raise ValueError('Cannot override practice or conflict')
        result = {}
        for q, vector in vectors.items():
            means, delta = split(vector)
            if not self.readouts:
                result[q] = (None, None)
                continue
            i = 1 if hybrid else 0
            dependency, change, direct = self.readouts[VIEWS[i]]
            route = dependency.sign(means[i])
            if route > 0:
                sign = change.sign(means[i])
                pair = (1, 0) if sign > 0 else (0, 1)
            else:
                if hybrid and not delta[i].any():
                    i = 0
                    direct = self.readouts['literal'][2]
                sign = direct.sign(delta[i])
                pair = (0, 0) if sign > 0 else (1, 1)
            result[q] = pair if route and sign else (None, None)
        self._check()
        return result
