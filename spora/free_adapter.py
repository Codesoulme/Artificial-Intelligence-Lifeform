"""Zero-initialized low-rank adapters for the frozen free-chat backbone."""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from spora.research_lowrank_residual import ZeroInitLowRankLinear


FORMAT_V1 = 'spora-deepseek-free-output-adapter-v1'
FORMAT_V2 = 'spora-deepseek-free-adapter-v2'
FORMAT_V3 = 'spora-deepseek-free-adapter-v3'


class ZeroInitLowRankLayerResidual(nn.Module):
    """Freeze one decoder layer and add a zero-output hidden-state residual."""

    def __init__(
        self,
        base,
        rank,
        *,
        alpha=None,
        parameter_dtype=None,
        hidden_size=None,
    ):
        super().__init__()
        if not isinstance(base, nn.Module):
            raise ValueError('Expected a decoder layer module')
        if type(rank) is not int or rank < 1:
            raise ValueError('Residual rank must be a positive integer')
        if hidden_size is None:
            norm = getattr(base, 'input_layernorm', None)
            weight = getattr(norm, 'weight', None)
            if weight is None or weight.ndim != 1:
                raise ValueError('Decoder layer hidden size is unavailable')
            hidden_size = weight.numel()
        if type(hidden_size) is not int or hidden_size < 1:
            raise ValueError('Hidden size must be a positive integer')
        if rank > hidden_size:
            raise ValueError('Residual rank exceeds the hidden size')
        self.base = base.requires_grad_(False)
        self.rank = rank
        self.alpha = float(rank if alpha is None else alpha)
        if not torch.isfinite(torch.tensor(self.alpha)) or self.alpha <= 0:
            raise ValueError('Residual alpha must be finite and positive')
        parameter = next(base.parameters())
        train_dtype = parameter.dtype if parameter_dtype is None else parameter_dtype
        self.down = nn.Parameter(
            torch.empty(
                rank,
                hidden_size,
                device=parameter.device,
                dtype=train_dtype,
            )
        )
        self.up = nn.Parameter(
            torch.zeros(
                hidden_size,
                rank,
                device=parameter.device,
                dtype=train_dtype,
            )
        )
        nn.init.normal_(self.down, mean=0.0, std=0.02)

    @property
    def attention_type(self):
        return self.base.attention_type

    def forward(self, *args, **kwargs):
        output = self.base(*args, **kwargs)
        hidden = output[0] if isinstance(output, tuple) else output
        if hidden.shape[-1] != self.down.shape[1]:
            raise ValueError('Decoder hidden width does not match the adapter')
        residual_inputs = hidden.to(dtype=self.down.dtype)
        residual = F.linear(
            F.linear(residual_inputs, self.down),
            self.up,
        )
        hidden = hidden + (
            residual.to(dtype=hidden.dtype)
            * (self.alpha / self.rank)
        )
        if isinstance(output, tuple):
            return (hidden,) + output[1:]
        return hidden


def _adapter_from_state(base, rank, state, *, linear):
    if linear:
        adapter = ZeroInitLowRankLinear(
            base,
            rank,
            parameter_dtype=torch.float32,
        )
    else:
        adapter = ZeroInitLowRankLayerResidual(
            base,
            rank,
            parameter_dtype=torch.float32,
        )
    missing, unexpected = adapter.load_state_dict(state, strict=False)
    missing_base_only = all(
        key == 'base.weight' or key.startswith('base.')
        for key in missing
    )
    if (
        not missing_base_only
        or set(unexpected)
        or not {'down', 'up'}.issubset(state)
    ):
        raise ValueError('Free adapter tensor mismatch')
    return adapter


def resolve_module(root, path):
    """Resolve a dotted module path and return its parent plus attribute."""

    if not isinstance(path, str) or not path.strip():
        raise ValueError('Module path must be nonempty text')
    parts = path.split('.')
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]


def load_free_adapter_bundle(base, path, *, expected_base_sha256):
    """Load a compact v2 bundle or a legacy output-head-only v1 bundle."""

    payload = torch.load(Path(path), map_location='cpu', weights_only=True)
    if payload.get('base_sha256') != expected_base_sha256:
        raise ValueError('Free adapter base mismatch')
    fmt = payload.get('format')
    rank = payload.get('rank')
    if type(rank) is not int or rank < 1:
        raise ValueError('Invalid free adapter rank')
    device = next(base.parameters()).device
    if fmt == FORMAT_V1:
        state = payload.get('state')
        if not isinstance(state, dict):
            raise ValueError('Invalid free output adapter payload')
        output_head = _adapter_from_state(
            base.lm_head,
            rank,
            state,
            linear=True,
        )
        return {
            'format': fmt,
            'layers': {},
            'output_head': output_head.to(device).eval().requires_grad_(False),
        }
    if fmt not in {FORMAT_V2, FORMAT_V3}:
        raise ValueError('Unsupported free adapter format')
    layer_states = payload.get('layer_states')
    projection_states = payload.get('projection_states', {})
    output_state = payload.get('output_head_state')
    if not isinstance(layer_states, dict) or not isinstance(projection_states, dict):
        raise ValueError('Adapter states are missing')
    layers = {}
    for raw_index, state in sorted(layer_states.items()):
        try:
            index = int(raw_index)
        except (TypeError, ValueError) as exc:
            raise ValueError('Layer adapter index is invalid') from exc
        if str(index) != str(raw_index):
            raise ValueError('Layer adapter index is not canonical')
        if not 0 <= index < len(base.model.layers):
            raise ValueError('Layer adapter index is out of range')
        if not isinstance(state, dict):
            raise ValueError('Layer adapter state is invalid')
        layers[index] = _adapter_from_state(
            base.model.layers[index],
            rank,
            state,
            linear=False,
        )
    projections = {}
    for path, state in sorted(projection_states.items()):
        if not isinstance(path, str) or not isinstance(state, dict):
            raise ValueError('Projection adapter state is invalid')
        try:
            parent, name = resolve_module(base, path)
        except AttributeError as exc:
            raise ValueError('Projection adapter path is invalid') from exc
        module = getattr(parent, name)
        if not isinstance(module, nn.Linear):
            raise ValueError('Projection adapter target is not linear')
        projections[path] = _adapter_from_state(
            module,
            rank,
            state,
            linear=True,
        )
    if not layers and not projections and output_state is None:
        raise ValueError('Free adapter bundle is empty')
    output_head = None
    if output_state is not None:
        if not isinstance(output_state, dict):
            raise ValueError('Output head adapter state is invalid')
        output_head = _adapter_from_state(
            base.lm_head,
            rank,
            output_state,
            linear=True,
        )
    return {
        'format': fmt,
        'layers': {
            index: adapter.to(device).eval().requires_grad_(False)
            for index, adapter in layers.items()
        },
        'projections': {
            path: adapter.to(device).eval().requires_grad_(False)
            for path, adapter in projections.items()
        },
        'output_head': (
            None
            if output_head is None
            else output_head.to(device).eval().requires_grad_(False)
        ),
    }
