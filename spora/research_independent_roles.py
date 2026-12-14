"""Isolated owner readout: one protected rank-one adjustment per reviewed frame."""
import torch

from .research_owner_learning import LocalRoles


class IndependentRoles:
    """Historical experiments only. Inputs are frozen; refresh consumes verified support snapshots."""

    def __init__(self, base, anchors, features):
        self.base = base.detach().clone()
        self.anchors = anchors.detach().clone()
        self.features = {s: x.detach().clone() for s, x in features.items()}
        self.units = {}
        self.keys = None

    def refresh(self, support):
        units = {}
        for frame, (label, dependencies) in sorted(support.items()):
            if type(label) is not int or label not in (0, 1, 2) or not dependencies:
                raise ValueError('Expected an attributed label and evidence')
            identity = label, tuple(dependencies)
            prior = self.units.get(frame)
            if prior and prior[0] == identity:
                units[frame] = prior
                continue
            expert = LocalRoles(self.base, self.anchors, self.features, {frame: identity})
            if expert.bank is None:
                raise ValueError('No direction outside protected span')
            units[frame] = identity, expert.bank
        keys = torch.stack([self.features[s] for s in units]) if units else None
        self.units, self.keys = units, keys

    def read(self, x):
        if (x.ndim != 1 or x.shape[0] != self.base.shape[0] or not torch.isfinite(x).all()
                or not torch.isclose(x.norm(), x.new_tensor(1.), atol=1e-5)):
            raise ValueError('Invalid role query')
        scores = x @ self.base
        parent = int(scores.argmax())
        if not self.units:
            return dict(single=parent, blend=parent, selected=None)
        # Match LocalRoles' eligibility test. No cross-example coefficient is fitted.
        similarity = self.keys @ x
        threshold = (self.anchors @ x).max() + 1e-6
        eligible = (similarity > threshold).nonzero().flatten().tolist()
        if not eligible:
            return dict(single=parent, blend=parent, selected=None)
        frames = list(self.units)
        winner = int(similarity.argmax())
        deltas = torch.stack([self.units[frames[i]][1].read(x) for i in eligible])
        weights = similarity[eligible] - threshold
        combined = (weights / weights.sum()) @ deltas
        return dict(single=int((scores + deltas[eligible.index(winner)]).argmax()),
                    blend=int((scores + combined).argmax()), selected=frames[winner])
