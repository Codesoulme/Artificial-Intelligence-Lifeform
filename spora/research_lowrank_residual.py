"""Identity-preserving low-rank residual modules for isolated structure studies."""

import torch
from torch import nn
from torch.nn import functional as F


class ZeroInitLowRankLinear(nn.Module):
    """A frozen linear map with a zero-output, trainable low-rank residual."""

    def __init__(self, base, rank, *, alpha=None, parameter_dtype=None):
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise ValueError('Expected a linear projection')
        if type(rank) is not int or rank < 1 or rank > min(base.in_features, base.out_features):
            raise ValueError('Residual rank is outside the projection dimensions')
        self.base = base.requires_grad_(False)
        self.rank = rank
        self.alpha = float(rank if alpha is None else alpha)
        if not torch.isfinite(torch.tensor(self.alpha)) or self.alpha <= 0:
            raise ValueError('Residual alpha must be finite and positive')
        train_dtype = base.weight.dtype if parameter_dtype is None else parameter_dtype
        self.down = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device,
                                             dtype=train_dtype))
        self.up = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device,
                                           dtype=train_dtype))
        nn.init.normal_(self.down, mean=0., std=0.02)

    def forward(self, inputs):
        base_output = self.base(inputs)
        residual_inputs = inputs.to(dtype=self.down.dtype)
        residual = F.linear(F.linear(residual_inputs, self.down), self.up)
        return base_output + residual.to(dtype=base_output.dtype) * (self.alpha / self.rank)

    def residual_norm(self):
        return float((self.up.detach().float().norm() * self.down.detach().float().norm()).item())
