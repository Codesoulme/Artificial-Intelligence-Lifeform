"""Retain budgeted exact history only during the start of a recurrent answer."""

import torch
from torch.nn import functional as F

from .research_recurrent_decode import AttentionReplacement, RecurrentDecodeLayer

RECENT = 128
OLDER = 48
DECODE_STEPS = 4


class OpeningExactDecodeLayer(RecurrentDecodeLayer):
    """Keep an exact branch for one prefill row and the first four decode rows."""

    def __init__(self, core, *, scale):
        super().__init__(core)
        self.scale = scale
        self.exact = None
        self.remaining_exact_steps = 0
        self.peak_exact_positions = 0

    def consume(self, query, key, value, *, include_far, batched_prefill, history=None):
        prefill = self.state is None
        if not prefill and query.shape[-2] != 1:
            raise ValueError('Opening exact attention requires one prefill followed by single-token decoding')
        recurrent = super().consume(query, key, value, include_far=include_far,
                                    batched_prefill=batched_prefill, history=history)
        if prefill:
            length = key.shape[-2]
            recent_start = max(0, length - RECENT)
            count = min(OLDER, recent_start)
            recent = torch.arange(recent_start, length, device=key.device)
            if count:
                earlier = torch.arange(count, device=key.device) * recent_start // count
                recent = torch.cat((earlier, recent))
            self.exact = key.index_select(-2, recent), value.index_select(-2, recent)
            self.remaining_exact_steps = DECODE_STEPS
        elif self.exact is not None:
            self.exact = tuple(torch.cat((saved, current), dim=-2)
                               for saved, current in zip(self.exact, (key, value), strict=True))
            self.remaining_exact_steps -= 1
        else:
            return recurrent

        exact_keys, exact_values = self.exact
        self.peak_exact_positions = max(self.peak_exact_positions, exact_keys.shape[-2])
        groups = query.shape[1] // exact_keys.shape[1]
        # Each exact query is the newest position, so all retained keys are causal.
        mixed = F.scaled_dot_product_attention(
            query[..., -1:, :], exact_keys.repeat_interleave(groups, dim=1),
            exact_values.repeat_interleave(groups, dim=1), scale=self.scale,
        ).to(recurrent.dtype)
        if self.remaining_exact_steps == 0:
            self.exact = None
        return torch.cat((recurrent[..., :-1, :], mixed), dim=-2) if prefill else mixed

    def reset(self):
        super().reset()
        self.exact = None
        self.remaining_exact_steps = 0
        self.peak_exact_positions = 0


class OpeningExactAttention(AttentionReplacement):
    """Inference-only recurrent attention with a bounded exact opening."""

    cache_layer_type = OpeningExactDecodeLayer

    def _new_cache_layer(self):
        return self.cache_layer_type(self.core, scale=self.source.scaling)

    def forward(self, *args, past_key_values=None, **kwargs):
        if past_key_values is None:
            raise ValueError('Opening exact attention requires a generation cache')
        return super().forward(*args, past_key_values=past_key_values, **kwargs)
