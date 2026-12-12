"""Protected parameter shadow for controlled damage and recovery experiments."""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import torch

from .language_training import atomic_save


def state_digest(state):
    digest = hashlib.sha256()
    for name in sorted(state):
        digest.update(name.encode('utf-8'))
        tensor = state[name].detach().cpu().contiguous()
        digest.update(str(tensor.dtype).encode())
        digest.update(json.dumps(list(tensor.shape)).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class DamageDiagnosis:
    """Element masks bound to the blueprint that produced the diagnosis."""

    source_digest: str
    atol: float
    rtol: float
    masks: dict

    def damaged_parameters(self):
        return sum(int(mask.sum()) for mask in self.masks.values())


class DnaShadow:
    """EMA shadow kept separate from active parameters and never auto-applied."""

    def __init__(self, tensors, alpha=.999, steps=0):
        if not 0 < alpha < 1:
            raise ValueError('Alpha must be between zero and one')
        if not tensors:
            raise ValueError('At least one tensor required')
        if any(not isinstance(k, str) or not isinstance(v, torch.Tensor) for k, v in tensors.items()):
            raise ValueError('Named tensor state required')
        if not all(bool(torch.isfinite(v).all()) for v in tensors.values()):
            raise ValueError('Nonfinite DNA state')
        self.alpha = float(alpha)
        self.steps = int(steps)
        self.tensors = {k: v.detach().cpu().clone() for k, v in tensors.items()}

    def update(self, active):
        if set(active) != set(self.tensors):
            raise ValueError('DNA and active tensor names differ')
        for name, value in active.items():
            value = value.detach().cpu()
            if value.shape != self.tensors[name].shape or value.dtype != self.tensors[name].dtype:
                raise ValueError('DNA tensor shape or dtype changed: '+name)
            if not bool(torch.isfinite(value).all()):
                raise ValueError('Nonfinite active tensor')
            self.tensors[name].mul_(self.alpha).add_(value, alpha=1-self.alpha)
        self.steps += 1

    def deviation_mask(self, active, *, atol=0., rtol=0.):
        """Return element deviations from this snapshot without treating zeros as damage."""
        tolerances = (atol, rtol)
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not torch.isfinite(torch.tensor(value))
            or value < 0
            for value in tolerances
        ):
            raise ValueError('Nonnegative finite tolerances required')
        if set(active) != set(self.tensors):
            raise ValueError('DNA and active tensor names differ')
        masks = {}
        for name, value in active.items():
            value = value.detach().cpu()
            if value.shape != self.tensors[name].shape or value.dtype != self.tensors[name].dtype:
                raise ValueError('DNA tensor shape or dtype changed: '+name)
            threshold = float(atol) + float(rtol) * self.tensors[name].abs()
            masks[name] = (~torch.isfinite(value)) | (
                (value - self.tensors[name]).abs() > threshold
            )
        return masks

    def diagnose(self, active, *, atol=0., rtol=0.):
        return DamageDiagnosis(
            source_digest=state_digest(self.tensors),
            atol=float(atol),
            rtol=float(rtol),
            masks=self.deviation_mask(active, atol=atol, rtol=rtol),
        )

    def repair_verified(self, active, diagnosis):
        if not isinstance(diagnosis, DamageDiagnosis):
            raise ValueError('DamageDiagnosis required')
        if diagnosis.source_digest != state_digest(self.tensors):
            raise ValueError('Damage diagnosis belongs to another blueprint')
        expected = self.deviation_mask(
            active,
            atol=diagnosis.atol,
            rtol=diagnosis.rtol,
        )
        if set(expected) != set(diagnosis.masks) or any(
            not torch.equal(expected[name], diagnosis.masks[name])
            for name in expected
        ):
            raise ValueError('Damage diagnosis does not match the active tensor')
        return self.repair_damaged(active, damage_masks=diagnosis.masks)

    def repair_damaged(self, active, *, damage_masks=None):
        """Repair only coordinates selected by a validated diagnosis."""
        if damage_masks is None:
            raise ValueError('Verified damage masks required')
        if set(active) != set(self.tensors):
            raise ValueError('DNA and active tensor names differ')
        if set(damage_masks) != set(active):
            raise ValueError('Damage mask must cover the active tensor names')
        repaired = {}
        damaged = {}
        for name, value in active.items():
            if value.shape != self.tensors[name].shape or value.dtype != self.tensors[name].dtype:
                raise ValueError('DNA tensor shape or dtype changed: '+name)
            mask = damage_masks[name]
            if mask.shape != value.shape or mask.dtype != torch.bool:
                raise ValueError('Damage mask shape or dtype differs: '+name)
            repaired[name] = torch.where(
                mask.cpu(),
                self.tensors[name],
                value.detach().cpu(),
            )
            damaged[name] = int(mask.sum())
        return repaired, damaged

    def snapshot(self):
        return {'format': 'spora-dna-shadow-v1', 'alpha': self.alpha,
                'steps': self.steps, 'tensors': {k: v.clone() for k, v in self.tensors.items()},
                'digest': state_digest(self.tensors)}

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_save(self.snapshot(), path)

    @classmethod
    def load(cls, path):
        payload = torch.load(path, map_location='cpu', weights_only=True)
        if payload.get('format') != 'spora-dna-shadow-v1' or state_digest(payload['tensors']) != payload.get('digest'):
            raise ValueError('Invalid or corrupted DNA shadow')
        shadow = cls(payload['tensors'], payload['alpha'], payload['steps'])
        return shadow
