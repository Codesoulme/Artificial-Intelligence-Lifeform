"""Isolated residual on frozen relation features. No runtime weight updates."""

import torch
from torch.nn import functional as F

from .research_relation_chain import encode_associations
from .research_ttt_ntp import LowRankFastWeight


def residual_bank(head, examples, *, anchors=None, ridge=.1):
    """Fit feedback margins relative to the parent; optional replay asks for zero drift."""
    center, direction = head['midpoint'], head['direction']
    if not examples or center.ndim != 1 or direction.shape != center.shape or not 0 < ridge <= 1:
        raise ValueError('Invalid feedback batch')
    if any(y not in ('alias', 'change') for _, y in examples):
        raise ValueError('Only explicit binary feedback is eligible')
    x = torch.stack([feat for feat, _ in examples]) - center
    if x.ndim != 2 or x.shape[1:] != center.shape or not torch.isfinite(x).all():
        raise ValueError('Unexpected feature matrix')
    logits = x @ direction
    # Margin units come only from the incoming batch, never from transfer or regression data.
    target = logits.abs().median().clamp_min(1e-6) * logits.new_tensor(
        [1 if y == 'change' else -1 for _, y in examples])
    residual = target - logits
    if anchors is not None:
        if (anchors.ndim != 2 or anchors.shape[1:] != center.shape or not len(anchors)
                or not torch.isfinite(anchors).all()):
            raise ValueError('Invalid old-feature anchors')
        x = torch.cat((x, anchors - center))
        residual = torch.cat((residual, residual.new_zeros(len(anchors))))
    if (x.norm(dim=1) < 1e-7).any():
        raise ValueError('Uninformative centered feature')
    return encode_associations(x, residual[:, None], ridge=ridge)


def adapted_margin(head, feature, bank=None):
    x = feature - head['midpoint']
    value = x @ head['direction']
    if bank is not None:
        if not isinstance(bank, LowRankFastWeight) or bank.shape != (1, x.numel()):
            raise ValueError('Incompatible feedback bank')
        value = value + bank.read(F.normalize(x, dim=0)).squeeze(-1)
    if not torch.isfinite(value):
        raise ValueError('Non-finite feedback score')
    return float(value)
