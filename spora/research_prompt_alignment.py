"""Estimate prompt-induced translation from fixed, paired anchors outside the test stream."""

from itertools import product

import torch
from torch.nn import functional as F


def translation(reference, alternate):
    if (reference.ndim != 2 or reference.shape != alternate.shape or len(reference) < 2
            or not reference.is_floating_point() or reference.dtype != alternate.dtype):
        raise ValueError('Expected matching paired anchor matrices')
    for matrix in (reference, alternate):
        norms = matrix.norm(dim=1)
        if not torch.allclose(norms, torch.ones_like(norms), atol=1e-5):
            raise ValueError('Expected normalized calibration observations')
    return (alternate - reference).mean(dim=0)


def align(feature, shift):
    if feature.ndim != 1 or feature.shape != shift.shape or not torch.isfinite(shift).all():
        raise ValueError('Incompatible prompt shift')
    if not torch.isclose(feature.norm(), feature.new_tensor(1.), atol=1e-5):
        raise ValueError('Invalid question feature')
    if not torch.count_nonzero(shift):
        return feature
    adjusted = feature - shift
    if adjusted.norm() < 1e-6:
        raise ValueError('Collapsed feature')
    return F.normalize(adjusted, dim=0)


def factor_summary(labels, views):
    keys = {''.join(bits) for bits in product('01', repeat=3)}
    if (not labels or set(views) != keys or any(len(col) != len(labels) for col in views.values())):
        raise ValueError('Expected a complete paired factorial design')
    factors = {}
    for index, name in enumerate(('name', 'frame', 'options')):
        edges = {}
        for start in sorted(keys):
            if start[index] == '1':
                continue
            end = start[:index] + '1' + start[index+1:]
            edges[start + ':' + end] = sum(a != b for a, b in zip(views[start], views[end], strict=True))
        factors[name] = {'flips': sum(edges.values()), 'comparisons': 4 * len(labels), 'edges': edges}
    stable = [len(set(items)) == 1 for items in zip(*views.values(), strict=True)]
    return dict(n=len(labels), factors=factors, stable=sum(stable),
                always_correct=sum(ok and pred == y for ok, pred, y in zip(stable, views['000'], labels, strict=True)),
                endpoint_flips=sum(a != b for a, b in zip(views['000'], views['111'], strict=True)))
