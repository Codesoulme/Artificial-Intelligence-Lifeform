"""Map addressed SPORA memory vectors into a frozen decoder's embedding space."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .open_base_memory import addressed_memory_controls
from .sleep_memory import history_site


@torch.no_grad()
def event_vectors(organism, state, key, event_time):
    controls, _ = addressed_memory_controls(organism, state, key, event_time)
    slot = int(controls['memory_slots'].item())
    vectors = []
    for index, (site, address) in enumerate(zip(organism.memories, controls['memory_addresses'], strict=True)):
        bank = state.current[index] if slot == 0 else history_site(state.pages[slot - 1], index)[0]
        vectors.append(site.retrieve([bank], address)[0])
    return torch.stack(vectors).detach()


class LatentEventReader(nn.Module):
    """Return bounded continuous inputs for an already resolved memory event."""

    def __init__(self, sites, memory_width, embedding_width, slots, token_norm, bottleneck=192):
        super().__init__()
        if any(type(size) is not int or size <= 0 for size in
               (sites, memory_width, embedding_width, slots, bottleneck)):
            raise ValueError('Expected positive reader dimensions')
        if not math.isfinite(token_norm) or token_norm <= 0:
            raise ValueError('Expected positive finite input norm')
        self.sites, self.memory_width = sites, memory_width
        self.embedding_width, self.slots, self.bottleneck = embedding_width, slots, bottleneck
        self.token_norm = float(token_norm)
        self.project = nn.Sequential(nn.Linear(sites * memory_width, bottleneck), nn.GELU(),
                                     nn.Linear(bottleneck, slots * embedding_width))

    def forward(self, evidence):
        if (evidence.ndim != 3 or evidence.shape[1:] != (self.sites, self.memory_width)
                or not evidence.is_floating_point() or not torch.isfinite(evidence).all()):
            raise ValueError('Expected finite [batch, sites, memory_width] evidence')
        projected = self.project(F.normalize(evidence.to(self.project[0].weight), dim=-1).flatten(1))
        projected = projected.reshape(-1, self.slots, self.embedding_width)
        return self.token_norm * F.normalize(projected, dim=-1)

    def config_dict(self):
        return {name: getattr(self, name) for name in
                ('sites', 'memory_width', 'embedding_width', 'slots', 'token_norm', 'bottleneck')}
