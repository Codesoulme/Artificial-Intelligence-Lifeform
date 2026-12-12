"""Validated in-memory recovery controller for monitored model parameters."""

from dataclasses import dataclass
import hashlib
from pathlib import Path

import torch

from .dna_shadow import DnaShadow
from .recovery_bundle_store import load_active_bundle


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


def _blueprint_monitoring(blueprint):
    indices = set()
    allowed_names = set()
    for key in blueprint.tensors:
        if '.' not in key:
            raise ValueError(f'Invalid blueprint parameter key: {key}')
        index_text, name = key.split('.', 1)
        if not index_text.isdigit() or not name:
            raise ValueError(f'Invalid blueprint parameter key: {key}')
        indices.add(int(index_text))
        allowed_names.add(name)
    if not indices or not allowed_names:
        raise ValueError('Blueprint does not contain monitored parameters')
    return tuple(sorted(indices)), frozenset(allowed_names)


def _resolve_layer_modules(layers, indices):
    resolved = {}
    for index in indices:
        try:
            resolved[index] = layers[index]
        except (IndexError, KeyError) as error:
            raise ValueError(f'Model layer is missing: {index}') from error
    return resolved


def verify_recovery_bundle(root, layers, *, repair=False, validate=None):
    """Verify or explicitly repair layers from the active recovery bundle."""
    active = load_active_bundle(root)
    blueprint_name = active['bundle']['metadata'].get(
        'blueprint_file',
        'exact.pt',
    )
    blueprint_path = Path(active['bundle']['path']) / blueprint_name
    if not blueprint_path.is_file():
        raise ValueError('Recovery bundle has no exact blueprint')
    blueprint = DnaShadow.load(blueprint_path)
    indices, allowed_names = _blueprint_monitoring(blueprint)
    layer_modules = _resolve_layer_modules(layers, indices)
    if repair:
        recovery = recover_if_needed(
            layer_modules,
            allowed_names,
            blueprint,
            validate=validate,
        )
    else:
        state = monitored_parameter_state(layer_modules, allowed_names)
        diagnosis = blueprint.diagnose(state)
        damaged = diagnosis.damaged_parameters()
        if damaged:
            raise ValueError(
                f'Model differs from recovery blueprint at {damaged} parameters'
            )
        digest = state_sha256(state)
        recovery = RecoveryResult(
            status='clean',
            repaired_parameters=0,
            active_digest=digest,
            repaired_digest=digest,
            diagnostics=diagnosis.masks,
        )
    return {
        'pointer': active['pointer'],
        'pointer_source': active['pointer_source'],
        'pointer_fallback': active['pointer_fallback'],
        'bundle_id': active['bundle']['bundle_id'],
        'manifest_sha256': active['bundle']['manifest_sha256'],
        'monitored_layers': list(indices),
        'recovery': recovery.as_dict(),
    }
