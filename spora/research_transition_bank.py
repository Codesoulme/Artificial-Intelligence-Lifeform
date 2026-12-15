"""Small experimental dual ridge model for verified binary transition pairs."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class TransitionBank:
    sources: tuple[tuple[str, str], ...]
    keys: torch.Tensor
    targets: torch.Tensor
    factor: torch.Tensor
    coefficients: torch.Tensor
    ridge: float = 1e-4

    @classmethod
    def empty(cls, width):
        if type(width) is not int or width < 1:
            raise ValueError('Invalid input width')
        return cls((), torch.empty(0, width, dtype=torch.double), torch.empty(0, 2, dtype=torch.double),
                   torch.empty(0, 0, dtype=torch.double), torch.empty(0, 2, dtype=torch.double))

    def _normalize(self, x):
        if (x.ndim != 2 or x.shape[1] != self.keys.shape[1] or not torch.isfinite(x).all()
                or not x.is_floating_point() or x.device.type != 'cpu'):
            raise ValueError('Invalid transition features')
        x = x.detach().double()
        norm = x.norm(dim=1, keepdim=True)
        if not torch.isfinite(norm).all() or (norm == 0).any():
            raise ValueError('Undefined transition direction')
        return x / norm

    def append(self, sources, vector, targets):
        pair = tuple(sources)
        if len(pair) != 2 or not all(isinstance(s, str) and s.strip() for s in pair) or pair[0] == pair[1]:
            raise ValueError('Expected two independent sources')
        if len(targets) != 2 or any(type(v) is not int or v not in (-1, 1) for v in targets):
            raise ValueError('Expected binary outcomes')
        key = self._normalize(vector[None])
        y = torch.tensor([targets], dtype=torch.double)
        if pair in self.sources:
            i = self.sources.index(pair)
            if torch.equal(self.keys[i], key[0]) and torch.equal(self.targets[i], y[0]):
                return self
            raise ValueError('Inconsistent transition replay')
        if any(set(pair).intersection(p) for p in self.sources):
            raise ValueError('Reused transition evidence')
        n = len(self.sources)
        # Border the existing Cholesky factor instead of refactoring the old Gram matrix.
        factor = self.factor.new_zeros((n+1, n+1))
        if n:
            factor[:n, :n] = self.factor
            cross = self.keys @ key.T
            factor[n, :n] = torch.linalg.solve_triangular(self.factor, cross, upper=False)[:, 0]
        residual = key.square().sum() + self.ridge - factor[n, :n].square().sum()
        if not torch.isfinite(residual) or residual <= 0:
            raise ValueError('Invalid transition factor')
        factor[n, n] = residual.sqrt()
        labels = torch.cat((self.targets, y))
        weights = torch.cholesky_solve(labels, factor)
        return TransitionBank(self.sources + (pair,), torch.cat((self.keys, key)), labels,
                              factor, weights, self.ridge)

    def without(self, revoked):
        revoked = set(revoked)
        if not revoked.issubset({s for pair in self.sources for s in pair}):
            raise ValueError('Unknown transition source')
        keep = [i for i, pair in enumerate(self.sources) if revoked.isdisjoint(pair)]
        if len(keep) == len(self.sources):
            return self
        keys, targets = self.keys[keep], self.targets[keep]
        system = keys @ keys.T + self.ridge * torch.eye(len(keep), dtype=keys.dtype)
        factor = torch.linalg.cholesky(system)
        return TransitionBank(tuple(self.sources[i] for i in keep), keys, targets, factor,
                              torch.cholesky_solve(targets, factor), self.ridge)

    def score(self, vectors):
        if not self.sources:
            return None
        return (self._normalize(vectors) @ self.keys.T) @ self.coefficients
