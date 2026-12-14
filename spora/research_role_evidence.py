"""Offline attribution: separate unique attribution from the choice between two mentions."""
from itertools import permutations

import torch
from torch.nn import functional as F

from .research_evidence_owner import fit_roles
from .research_relation_chain import encode_associations


def contrasts(frames):
    for pattern, names, values in frames:
        if (len(values) != 3 or len(set(values)) != 3 or len({len(v) for v in values}) != 1
                or len(names) != 2 or names[0] == names[1] or pattern.index('{x}') > pattern.index('{y}')
                or any(pattern.count('{'+k+'}') != 1 for k in 'xyabcq')):
            raise ValueError('Expected two mentions and three exchangeable attributes')
        for query in values:
            bag = None
            for order in permutations(values):
                text = pattern.format(x=names[0], y=names[1], a=order[0], b=order[1], c=order[2], q=query)
                if bag is None:
                    bag = sorted(text)
                if sorted(text) != bag or ''.join(c for c in text if c in names) != names:
                    raise ValueError('Unbalanced contrast')
                yield text, order.index(query)


def paired(y, pred):
    labels = torch.as_tensor(y).reshape(-1, 6)
    p = torch.as_tensor(pred).reshape_as(labels)
    if not (torch.sort(labels, dim=1).values == torch.tensor([0, 0, 1, 1, 2, 2])).all():
        raise ValueError('Missing matched conditions')
    right = labels == p
    known = labels != 2
    return dict(six=int(right.all(1).sum()), four=int((right | ~known).all(1).sum()),
                evidence=int(((p != 2) == known).all(1).sum()),
                fixed=int((p == p[:, :1]).all(1).sum()))


def _separate(scores):
    return torch.stack((scores[:, :2].amax(1)-scores[:, 2], scores[:, 0]-scores[:, 1]), 1)


def _decide(scores):
    valid, first = scores.unbind(1)
    return torch.where(valid < 0, 2, (first < 0).long())


def _targets(y):
    return (y != 2).float()*2-1, (y == 0).float()*2-1


def fit_split(x, labels):
    y = torch.as_tensor(labels)
    valid, first = _targets(y)

    def ridge(features, target):
        m = F.normalize(features.float(), dim=1)
        return m.T @ torch.linalg.solve(m @ m.T + .1*torch.eye(len(m)), target)

    keep = y != 2
    if set(y.tolist()) != {0, 1, 2}:
        raise ValueError('Need both mentions and unresolved samples')
    return torch.stack((ridge(x, valid), ridge(x[keep], first[keep])), 1)


class ProtectedRoles:
    """Rebuild a removable residual from active rows, without training on any evaluation group."""

    def __init__(self, base, anchors, x, labels):
        self.base = base
        self.banks = ()
        if (len(labels) != len(x) or not set(labels) <= {0, 1, 2} or not torch.isfinite(x).all()
                or not torch.isfinite(anchors).all() or not torch.isfinite(base).all()):
            raise ValueError('Invalid update')
        if not len(labels):
            return
        _, s, v = torch.linalg.svd(anchors.double(), full_matrices=False)
        basis = v[s > 1e-8]
        residual = (x.double() - x.double() @ basis.T @ basis).float()
        norm = residual.norm(dim=1)
        if (norm <= 1e-5).any():
            raise ValueError('Cannot edit a protected direction')
        y = torch.as_tensor(labels)
        known = y != 2
        raw = x @ base
        valid, first = _targets(y)
        separate = _separate(raw)
        targets = F.one_hot(y, 3).float() - raw
        gate = valid - separate[:, 0]
        who = first - separate[:, 1]
        # Match the existing protected association fit. No unknown row votes for a person.
        self.banks = (encode_associations(residual, targets/norm[:, None], ridge=.001),
                      encode_associations(residual, gate[:, None]/norm[:, None], ridge=.001),
                      encode_associations(residual[known], who[known, None]/norm[known, None], ridge=.001)
                      if known.any() else None)

    def scores(self, x):
        raw = x @ self.base
        split = _separate(raw)
        if not self.banks:
            return raw, split
        joint, gate, who = self.banks
        split[:, 0] += gate.read(x).flatten()
        if who is not None:
            split[:, 1] += who.read(x).flatten()
        return raw + joint.read(x), split

    def predict(self, x):
        joint, split = self.scores(x)
        return joint.argmax(1), _decide(split)


def compare(base, anchors, anchor_labels, train, labels, test):
    data = torch.cat((anchors, train))
    y = anchor_labels + labels
    joint = fit_roles(data, y)
    separate = fit_split(data, y)
    protected = ProtectedRoles(base, anchors, train, labels)
    keep, divided = protected.predict(test)
    scores = protected.scores(anchors)
    ref = anchors @ base
    drift = max(float((s-r).abs().max()) for s, r in zip(scores, (ref, _separate(ref))))
    nearest = torch.tensor(y)[(test @ data.T).argmax(1)]
    return dict(parent=(test @ base).argmax(1), nearest=nearest, joint=(test @ joint).argmax(1),
                split=_decide(test @ separate), protected=keep, divided=divided), drift
