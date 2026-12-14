"""Research only: reversible, batch-local transfer of paired context differences."""
from contextlib import contextmanager
from contextvars import ContextVar

import torch


_ACTIVE = ContextVar('spora_role_transfer', default=None)


def directions(support, contrasts):
    """Estimate separate prompt and decoding effects, net of the count control."""
    if not support:
        return None
    groups = [[], [], []]
    for text, (label, receipt) in support.items():
        if type(label) is not int or label not in range(3):
            raise ValueError('Unknown numeric role')
        delta = contrasts[receipt]
        if (delta.ndim != 2 or delta.shape[0] != 2 or delta.dtype != torch.float32
                or not torch.isfinite(delta).all()):
            raise ValueError('Invalid contrast')
        groups[label].append(delta)
    if not all(groups):
        raise ValueError('Missing role control')
    means = torch.stack([torch.stack(group).mean(0) for group in groups])
    return means - means[1:2]


@contextmanager
def intervene(layer, bank, roles, *, steps, gain, limit):
    """One greedy batch only. Never change earlier prompt positions or logits directly."""
    if bank is None:
        yield
        return
    if (_ACTIVE.get() is not None or not roles or any(type(i) is not int or i not in range(3) for i in roles)
            or bank.ndim != 3 or bank.shape[:2] != (3, 2) or bank.dtype != torch.float32
            or not torch.isfinite(bank).all() or type(steps) is not int or not 1 <= steps <= 256
            or not 0 < gain <= 10 or not 0 < limit <= 1):
        raise ValueError('Invalid intervention')
    selected = bank[list(roles)] * gain
    scope = object()
    step = 0

    def inject(_module, _args, out):
        nonlocal step
        if _ACTIVE.get() is not scope or step >= steps:
            return None
        if (out.ndim != 3 or out.shape[0] != len(roles) or out.shape[2] != selected.shape[2]
                or (step and out.shape[1] != 1)):
            raise ValueError('Expected cached decoding with stable batch order')
        delta = selected[:, int(step > 0)]
        current = out[:, -1].float()
        ratio = limit * current.norm(dim=-1, keepdim=True) / delta.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        updated = out.clone()
        updated[:, -1] = (current + delta * ratio.clamp_max(1)).to(out.dtype)
        step += 1
        return updated

    handle = layer.register_forward_hook(inject)
    token = _ACTIVE.set(scope)
    try:
        yield
        if not step:
            raise ValueError('Intervention layer did not run')
    finally:
        handle.remove()
        _ACTIVE.reset(token)
