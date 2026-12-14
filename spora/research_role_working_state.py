"""Bounded fast weights for independent roles in a live conversation."""

from dataclasses import dataclass
import re

import torch
from torch import nn

from .research_ttt_ntp import LowRankFastWeight


@dataclass(frozen=True)
class RoleWorkingState:
    """Keep independently editable role bindings even when their values share a type."""

    entries: tuple[tuple[str, LowRankFastWeight], ...] = ()

    def __post_init__(self):
        names = [role for role, _ in self.entries]
        if len(names) > 5 or len(names) != len(set(names)):
            raise ValueError('Conversation state requires at most five distinct roles')
        if any(not isinstance(role, str) or not role.strip() or not isinstance(value, LowRankFastWeight)
               for role, value in self.entries):
            raise ValueError('Each role must name its own fast weight')

    def update(self, changes):
        return RoleWorkingState(tuple((dict(self.entries) | changes).items()))


class RoleDescriptorEmbedding(nn.Module):
    """Project frozen language embeddings instead of learning a closed list of role IDs."""

    def __init__(self, vectors):
        super().__init__()
        self.register_buffer('vectors', vectors.detach().float(), persistent=False)
        self.projection = nn.Linear(vectors.shape[-1], 24, bias=False)

    def forward(self, role_indices):
        value = self.vectors[role_indices]
        return self.projection(nn.functional.normalize(value, dim=-1) * value.shape[-1] ** .5)


ROLE_FEATURES = 4
ROLE_SEPARATORS = re.compile(r'[，,、；;。！？!?：:\n]')


def role_positions(text, role, *, width=None):
    """Mark the closest mention of this address for every input character."""
    width = len(text) if width is None else width
    if not role or width < len(text):
        raise ValueError('Role indexing needs an address and room for the turn')
    signals = torch.zeros(width, ROLE_FEATURES)
    mentions = [m.span() for m in re.finditer(re.escape(role), text)]
    if mentions:
        positions = torch.arange(len(text))[:, None]
        locations = torch.tensor(mentions)
        starts = positions - locations[:, 0]
        ends = positions - locations[:, 1] + 1
        closest = (starts.abs() + ends.abs()).argmin(dim=1, keepdim=True)
        start, end = (dist.gather(1, closest).squeeze(1) for dist in (starts, ends))
        signals[:len(text)] = torch.stack((start.clamp(-24, 24) / 8., end.clamp(-24, 24) / 8.,
                                           ((start >= 0) & (end <= 0)).float(), torch.ones_like(end)), dim=-1)
    return signals


def role_clauses(text, roles, *, width=None):
    """Expose local spans under explicitly mentioned roles; a comma can continue a role."""
    width = len(text) if width is None else width
    if width < len(text):
        raise ValueError('Role scope needs room for the full turn')
    scopes = {role: torch.zeros(width, dtype=torch.long) for role in roles}
    active = ()
    start = 0
    spans = [(mark.start(), mark.group()) for mark in ROLE_SEPARATORS.finditer(text)] + [(len(text), '')]
    for index, (end, separator) in enumerate(spans, start=1):
        clause = text[start:end]
        mentioned = tuple(role for role in roles if role in clause)
        if mentioned:
            active = mentioned
        for role in active:
            scopes[role][start:end] = index
        if separator not in ('，', ',', '：', ':'):
            active = ()
        start = end + 1
    return scopes
