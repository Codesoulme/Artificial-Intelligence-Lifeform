"""Small, explicit parameter blending helpers for controlled probes."""

import torch


def blend_tensor_(target, source, alpha):
    if (
        not isinstance(target, torch.Tensor)
        or not isinstance(source, torch.Tensor)
        or target.shape != source.shape
        or not target.is_floating_point()
        or not source.is_floating_point()
    ):
        raise ValueError('Blend tensors must have matching floating shapes')
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise ValueError('Blend alpha must be numeric')
    if not 0 <= alpha <= 1:
        raise ValueError('Blend alpha must be between zero and one')
    target.mul_(1.0 - float(alpha))
    target.add_(source.to(device=target.device, dtype=target.dtype), alpha=float(alpha))
