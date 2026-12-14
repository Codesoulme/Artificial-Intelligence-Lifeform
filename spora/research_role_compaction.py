"""Compile a frozen snapshot of two alternative attribution updates on CPU."""
import torch

from .research_role_evidence import _decide, _separate


def compile_delta(model, anchors, *, project=True):
    """Pack the joint and factorized updates side by side, without changing the active set."""
    if (anchors.ndim != 2 or not len(anchors) or anchors.shape[1] != model.base.shape[0]
            or not torch.isfinite(anchors).all()):
        raise ValueError('Expected a finite protection matrix')
    delta = torch.zeros(model.base.shape[0], 5, dtype=torch.double)
    if not model.banks:
        return delta
    for bank, cols in zip(model.banks, (slice(0, 3), slice(3, 4), slice(4, 5)), strict=True):
        if bank is not None:
            delta[:, cols] = bank.keys.double().T @ bank.values.double()
    if project:
        # Quantized keys may have reacquired a small component in the protected span.
        _, _, vh = torch.linalg.svd(anchors.double(), full_matrices=False)
        basis = vh[:int(torch.linalg.matrix_rank(anchors.double()))]
        delta -= basis.T @ (basis @ delta)
        if (anchors.double() @ delta).abs().max() > 1e-10:
            raise ValueError('Protection residual too large')
    if not torch.isfinite(delta).all():
        raise ValueError('Nonfinite compiled update')
    return delta


def scores(x, base, delta):
    raw = x @ base
    ref = torch.cat((raw, _separate(raw)), 1)
    values = (ref.double() + x.double() @ delta).to(ref.dtype)
    if not torch.isfinite(values).all():
        raise ValueError('Invalid compiled scores')
    return values


def predictions(values):
    return values[:, :3].argmax(1), _decide(values[:, 3:])
