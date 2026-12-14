"""Paired topic contrasts for frozen attribution units. No label or query-set statistics."""
import torch

from .research_role_routing import RoleRouting, density


class TopicSpace:
    def __init__(self, pairs, *, shuffle=False):
        if (pairs.ndim != 3 or min(pairs.shape[:2]) < 2 or pairs.shape[2] < pairs.shape[1]
                or not torch.isfinite(pairs).all()):
            raise ValueError('Expected finite frame by topic by feature matrix')
        data = pairs.detach().double()
        if shuffle:
            generator = torch.Generator().manual_seed(20261215)
            data = torch.stack([row[torch.randperm(len(row), generator=generator)] for row in data])
        self.center = pairs.detach().double().mean((0, 1))
        # Differences within a sentence frame cancel its shared role and wording.
        contrasts = (data[:, 1:] - data[:, :1]).mean(0)
        _, s, self.basis = torch.linalg.svd(contrasts, full_matrices=False)
        if s.min() < 1e-8:
            raise ValueError('Degenerate topic directions')

    def remove(self, x):
        centered = x.double()-self.center
        projected = x.double() - (centered @ self.basis.T) @ self.basis
        norm = projected.norm(dim=-1, keepdim=True)
        if not torch.isfinite(norm).all() or (norm < 1e-8).any():
            raise ValueError('Unusable projected vector')
        return projected / norm


class ProjectedRoles:
    """Change the search and residual inputs separately, never the parent score or stored weights."""

    def __init__(self, model, space):
        self.model, self.space = model, space
        self.router = RoleRouting(model)
        self.frames = self.router.frames
        if self.frames:
            self.anchors = space.remove(model.anchors)
            self.keys = space.remove(model.keys)
            self.penalties = (density(self.anchors, self.anchors, exclude_self=True)/2,
                              density(self.keys, self.anchors)/2)

    def read(self, x):
        parent, baseline = self.router.read(x)
        original = baseline['local']
        projected = self.space.remove(x)
        index = None
        if self.frames:
            index = self.router._pick(self.anchors @ projected-self.penalties[0],
                                      self.keys @ projected-self.penalties[1])
        frame = None if index is None else self.frames[index]
        scores = x @ self.model.base

        def apply(key, vector):
            if key is None:
                return parent, parent, None
            (label, _), bank = self.router.snapshot[key]
            return int((scores + bank.read(vector)).argmax()), label, key

        answers = dict(local=original, search=apply(frame, x), residual=apply(original[2], projected.float()),
                       both=apply(frame, projected.float()))
        if self.model.units is not self.router.snapshot:
            raise ValueError('Source refresh interrupted read')
        return parent, answers
