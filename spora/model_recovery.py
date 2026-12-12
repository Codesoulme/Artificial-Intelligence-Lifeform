"""Validated in-memory recovery controller for monitored model parameters."""

from dataclasses import dataclass
import hashlib

import torch

from .dna_shadow import DnaShadow


def _parameter_map(layers, allowed_names):
    if not isinstance(layers, dict) or not layers:
        raise ValueError('Layer mapping is required')
    allowed_names = frozenset(allowed_names)
    if not allowed_names:
        raise ValueError('At least one monitored parameter name is required')
    parameters = {}
    for index, layer in sorted(layers.items()):
        if type(index) is not int or index < 0:
            raise ValueError('Layer indices must be nonnegative integers')
        for name, parameter in layer.named_parameters():
            if name in allowed_names:
                parameters[f'{index}.{name}'] = parameter
    expected_suffixes = allowed_names
    actual_suffixes = {
        key.split('.', 1)[1]
        for key in parameters
        if '.' in key
    }
    if actual_suffixes != expected_suffixes:
        missing = sorted(expected_suffixes - actual_suffixes)
        raise ValueError(f'Monitored parameters are missing: {missing}')
    return parameters


def monitored_parameter_state(layers, allowed_names):
    """Capture the exact monitored tensors keyed by layer and parameter name."""
    parameters = _parameter_map(layers, allowed_names)
    return {
        name: parameter.detach().cpu().clone()
        for name, parameter in parameters.items()
    }


def apply_monitored_parameter_state(layers, allowed_names, state):
    """Validate and apply a complete monitored state without partial writes."""
    parameters = _parameter_map(layers, allowed_names)
    if not isinstance(state, dict) or set(state) != set(parameters):
        raise ValueError('Monitored parameter state has different keys')
    staged = []
    for name, parameter in parameters.items():
        value = state[name]
        if (
            not isinstance(value, torch.Tensor)
            or value.shape != parameter.shape
            or value.dtype != parameter.dtype
            or not bool(torch.isfinite(value).all())
        ):
            raise ValueError(f'Invalid monitored parameter tensor: {name}')
        staged.append((parameter, value.detach().to(parameter.device)))
    with torch.no_grad():
        for parameter, value in staged:
            parameter.copy_(value)


def state_sha256(state):
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        digest.update(name.encode('utf-8'))
        digest.update(str(tensor.dtype).encode('ascii'))
        digest.update(str(tuple(tensor.shape)).encode('ascii'))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class RecoveryResult:
    status: str
    repaired_parameters: int
    active_digest: str
    repaired_digest: str
    diagnostics: dict

    def as_dict(self):
        return {
            'status': self.status,
            'repaired_parameters': self.repaired_parameters,
            'active_digest': self.active_digest,
            'repaired_digest': self.repaired_digest,
            'diagnostics': {
                name: int(mask.sum())
                for name, mask in self.diagnostics.items()
            },
        }


def recover_if_needed(layers, allowed_names, blueprint, *, validate=None):
    """Repair diagnosed parameters and roll back if validation does not pass."""
    if not isinstance(blueprint, DnaShadow):
        raise ValueError('DnaShadow blueprint required')
    active = monitored_parameter_state(layers, allowed_names)
    diagnosis = blueprint.diagnose(active)
    damaged = diagnosis.damaged_parameters()
    active_digest = state_sha256(active)
    if damaged == 0:
        return RecoveryResult(
            status='clean',
            repaired_parameters=0,
            active_digest=active_digest,
            repaired_digest=active_digest,
            diagnostics=diagnosis.masks,
        )
    repaired, _ = blueprint.repair_verified(active, diagnosis)
    repaired_digest = state_sha256(repaired)
    if state_sha256(repaired) != state_sha256(blueprint.tensors):
        raise ValueError('Verified recovery did not reproduce the blueprint')
    apply_monitored_parameter_state(layers, allowed_names, repaired)
    if validate is not None:
        try:
            accepted = validate()
            if isinstance(accepted, dict):
                accepted = bool(accepted.get('passed', accepted.get('promote', False)))
            if not accepted:
                raise ValueError('Recovered model failed validation')
        except BaseException:
            apply_monitored_parameter_state(layers, allowed_names, active)
            raise
    return RecoveryResult(
        status='repaired',
        repaired_parameters=damaged,
        active_digest=active_digest,
        repaired_digest=repaired_digest,
        diagnostics=diagnosis.masks,
    )
