"""Research-only interpolation between parent and recurrent attention.

The two branches must not share a DynamicCache layer. A cached run requires an
explicit session; discard it after any failure or change of gate. This module
does not persist state or install itself into a production model.
"""

from contextlib import contextmanager

import torch
from torch import nn
from transformers.cache_utils import DynamicCache

from .research_recurrent_decode import AttentionReplacement
from .research_recurrent_attention import is_append_only_causal_mask


class GatedRecurrentAttention(nn.Module):
    """Keep parent output at gate zero, interpolate towards a trained branch."""

    def __init__(self, parent, recurrent, config):
        super().__init__()
        if not isinstance(recurrent, AttentionReplacement) or recurrent.source is not parent:
            raise ValueError('Recurrent branch must reference the identical parent attention')
        self.parent = parent
        self.recurrent = recurrent
        self.config = config
        self.gate = nn.Parameter(torch.zeros((), dtype=torch.float32, device=parent.qkv.weight.device))
        self._session = None

    @contextmanager
    def session(self, *, unmasked_is_unpadded_causal=False):
        """Create private branch state for exactly one append-only generation."""
        if self._session is not None:
            raise RuntimeError('Nested or concurrent sessions are unsupported')
        if type(unmasked_is_unpadded_causal) is not bool:
            raise ValueError('The unmasked input declaration must be boolean')
        state = {'parent_cache': None, 'side_cache': DynamicCache(config=self.config),
                 'unmasked_is_unpadded_causal': unmasked_is_unpadded_causal,
                 'gate': None, 'failed': False}
        self._session = state
        try:
            yield
        finally:
            self._session = None

    def forward(self, hidden_states, position_embeddings, attention_mask=None, past_key_values=None,
                position_ids=None, cache_position=None, **kwargs):
        inputs = dict(hidden_states=hidden_states, position_embeddings=position_embeddings,
                      attention_mask=attention_mask, position_ids=position_ids,
                      cache_position=cache_position, **kwargs)
        if not bool(torch.isfinite(self.gate.detach()).all()):
            if self._session is not None:
                self._session['failed'] = True
            raise ValueError('Nonfinite gate')
        if past_key_values is None:
            needs_branch = torch.is_grad_enabled() or float(self.gate.detach()) != 0.0
            if needs_branch:
                self._validate_branch_input(hidden_states, attention_mask, cache_position)
            parent_output, weights = self.parent(past_key_values=None, **inputs)
            # During training the gate needs the branch value to receive gradients.
            if not torch.is_grad_enabled() and float(self.gate.detach()) == 0.0:
                return parent_output, weights
            branch_output, _ = self.recurrent(past_key_values=None, **inputs)
            if not bool(torch.isfinite(branch_output).all()):
                raise ValueError('Nonfinite recurrent output')
            return parent_output + self.gate.tanh().to(parent_output.dtype) * (branch_output - parent_output), weights

        state = self._session
        if state is None or state['failed']:
            raise RuntimeError('Cached inference needs a healthy explicit session')
        try:
            if torch.is_grad_enabled() or type(past_key_values) is not DynamicCache or past_key_values.offloading:
                raise ValueError('Cached research inference requires no-grad and a non-offloaded DynamicCache')
            if hidden_states.ndim != 3 or hidden_states.shape[0] != 1:
                raise ValueError('Only one unpadded sequence is supported')
            index = self.parent.layer_idx
            current_gate = float(self.gate.detach())
            if state['parent_cache'] is None:
                if past_key_values.get_seq_length(index) != 0:
                    raise ValueError('Session must start with an empty cache for this layer')
                state['parent_cache'], state['gate'] = past_key_values, current_gate
            if state['parent_cache'] is not past_key_values or state['gate'] != current_gate:
                raise ValueError('Cache or gate changed during a session')
            start = past_key_values.get_seq_length(index)
            expected = torch.arange(start, start + hidden_states.shape[1], device=hidden_states.device)
            if cache_position is None or not torch.equal(cache_position, expected):
                raise ValueError('Positions must be contiguous and append-only')
            side = state['side_cache']
            if current_gate != 0.0 and side.get_seq_length(index) != start:
                raise ValueError('Parent and recurrent sequence lengths differ')
            if current_gate != 0.0:
                self._validate_branch_input(hidden_states, attention_mask, cache_position)
            parent_output, weights = self.parent(past_key_values=past_key_values, **inputs)
            if current_gate == 0.0:
                return parent_output, weights
            branch_output, _ = self.recurrent(past_key_values=side, **inputs)
            if not bool(torch.isfinite(branch_output).all()):
                raise ValueError('Nonfinite recurrent output; discard both caches')
            if side.get_seq_length(index) != past_key_values.get_seq_length(index):
                raise RuntimeError('Branch state did not advance with the parent')
            return parent_output + self.gate.tanh().to(parent_output.dtype) * (branch_output - parent_output), weights
        except Exception:
            state['failed'] = True
            raise

    def _validate_branch_input(self, hidden, mask, positions):
        if hidden.ndim != 3 or hidden.shape[0] != 1 or positions is None:
            raise ValueError('Recurrent branch requires one sequence and explicit positions')
        if mask is None:
            if self._session is None or not self._session['unmasked_is_unpadded_causal']:
                raise ValueError('Caller must explicitly establish unmasked causal inputs have no padding')
        elif not is_append_only_causal_mask(mask, positions, hidden.shape[1]):
            raise ValueError('Unsupported recurrent attention mask')
