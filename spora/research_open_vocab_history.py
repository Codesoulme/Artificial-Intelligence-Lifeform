"""Research storage for vocabulary-aligned vectors in paged SPORA fast weights."""

from copy import copy

import torch
from torch.nn import functional as F


class OpenVocabularyHistory:
    """One temporal memory site with a matrix per token position and shared RLS precision."""

    format = 'spora-open-vocabulary-history-v1'

    def __init__(self, organism, slots, *, max_pages=16):
        config = organism.config
        if (config.temporal_kind != 'split' or config.history_writer != 'rls'
                or config.current_address != 'orthogonal'):
            raise ValueError('Expected a split orthogonal SPORA memory site with RLS history')
        if type(slots) is not int or not 2 <= slots <= 32 or type(max_pages) is not int or not 1 <= max_pages <= 16:
            raise ValueError('Invalid memory capacity')
        self.organism, self.site = organism, organism.memories[0]
        self.slots, self.max_pages = slots, max_pages
        self.width, self.time_count, self.key_count = config.memory_width, config.time_count, config.key_count
        self.current = self.site.current_basis.new_zeros(slots, self.width, self.width)
        self.pages = []
        self.owners = []

    def _key(self, key):
        if type(key) is not int or not 0 <= key < self.key_count:
            raise ValueError('Key outside memory domain')

    def _address(self, key, local):
        keys = torch.tensor([key], dtype=torch.long, device=self.current.device)
        modes = torch.ones_like(keys)
        _, bound = self.organism.representation(keys, modes, torch.full_like(keys, local))
        return self.organism.memory_address(self.site, bound, keys, modes).expand(self.slots, -1)

    @torch.no_grad()
    def write(self, key, targets):
        self._key(key)
        if (not isinstance(targets, torch.Tensor) or targets.shape != (self.slots, self.width)
                or not targets.is_floating_point() or not torch.isfinite(targets).all()):
            raise ValueError('Expected finite slot-by-width target vectors')
        time = len(self.owners)
        page, local = divmod(time, self.time_count)
        if page >= self.max_pages:
            raise ValueError('History capacity reached')
        targets = targets.to(self.current)
        matrices, precision = (self.pages[page] if local else
                               (torch.zeros_like(self.current), self.site.initial[2].detach().clone()))
        q = self._address(key, local)
        fast = [self.current, matrices, precision.expand(self.slots, -1, -1)]
        updated, _ = self.site.write_temporal(fast, [], q, targets, q.new_ones(self.slots),
                                              torch.ones(self.slots, dtype=torch.long, device=q.device), False)
        active = self.site.current_basis[key]
        residual = targets - self.current @ active
        current = self.current + residual.unsqueeze(-1) * active
        if not all(bool(torch.isfinite(tensor).all()) for tensor in (current, updated[1], updated[2])):
            raise ValueError('Nonfinite memory write')
        candidate = (updated[1].detach(), updated[2][0].detach().clone())
        if local:
            self.pages[page] = candidate
        else:
            self.pages.append(candidate)
        self.current = current
        self.owners.append(key)
        return time

    @torch.no_grad()
    def read(self, key, event=None):
        self._key(key)
        if event is None:
            return self.current @ self.site.current_basis[key] if key in self.owners else None
        if type(event) is not int or event < 0:
            raise ValueError('Expected a nonnegative observation index')
        if event >= len(self.owners) or self.owners[event] != key:
            return None
        page, local = divmod(event, self.time_count)
        return self.site.retrieve([self.pages[page][0]], self._address(key, local))

    def snapshot(self):
        return {'format': self.format, 'slots': self.slots, 'max_pages': self.max_pages,
                'current': self.current.detach().cpu().clone(), 'owners': list(self.owners),
                'pages': [(matrix.detach().cpu().clone(), precision.detach().cpu().clone())
                          for matrix, precision in self.pages]}

    def fork(self):
        """Stage one write while reusing immutable matrices from the published state."""
        staged = copy(self)
        staged.pages = list(self.pages)
        staged.owners = list(self.owners)
        return staged

    @classmethod
    def restore(cls, organism, payload):
        if payload['format'] != cls.format:
            raise ValueError('Unsupported open vocabulary memory format')
        state = cls(organism, payload['slots'], max_pages=payload['max_pages'])
        owners, pages = payload['owners'], payload['pages']
        if (not isinstance(owners, list) or not isinstance(pages, list)
                or len(pages) != (len(owners) + state.time_count - 1) // state.time_count
                or len(pages) > state.max_pages):
            raise ValueError('Memory index does not match page count')
        for owner in owners:
            state._key(owner)

        def checked(tensor, shape):
            if (not isinstance(tensor, torch.Tensor) or tensor.shape != shape
                    or tensor.dtype != state.current.dtype or not torch.isfinite(tensor).all()):
                raise ValueError('Invalid persisted memory tensor')
            return tensor.detach().to(state.current).clone()

        state.current = checked(payload['current'], state.current.shape)
        state.pages = [(checked(matrix, state.current.shape), checked(precision, (state.width, state.width)))
                       for matrix, precision in pages]
        state.owners = list(owners)
        return state


class AlignedVocabulary:
    """Shared word directions for every token in the frozen language head."""

    def __init__(self, weight, width, seed, eos):
        generator = torch.Generator().manual_seed(seed)
        basis = torch.linalg.qr(torch.randn(weight.shape[1], width, generator=generator)).Q.to(weight.device)
        projected = torch.cat([chunk.float() @ basis for chunk in weight.detach().split(8192)])
        self.codebook = F.normalize(projected, dim=-1)
        self.eos = eos
        self.scale = 24. * (weight.shape[1] / width) ** .5 * float(projected.norm(dim=-1).median())

    def encode(self, token_ids, slots):
        if (not 0 < len(token_ids) < slots or any(type(token) is not int or token < 0
                or token >= len(self.codebook) or token == self.eos for token in token_ids)):
            raise ValueError('Value does not fit the memory slot capacity')
        vectors = self.codebook.new_zeros(slots, self.codebook.shape[1])
        vectors[:len(token_ids) + 1] = self.codebook[[*token_ids, self.eos]]
        return vectors

    def scores(self, vectors):
        values = vectors.to(self.codebook)
        scores = F.normalize(values, dim=-1) @ self.codebook.T
        scores[values.norm(dim=-1) < .2] = 0
        return scores
