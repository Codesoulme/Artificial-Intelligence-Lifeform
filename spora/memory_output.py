"""Neural output conditioning for finite SPORA memory values.

The adapter is deliberately separate from decoder feature layers. It receives
the native memory logits selected by the caller and produces a vocabulary bias
for generation. It has no symbolic answer table and is inactive when no memory
logits are supplied.
"""
import math

import torch
from torch import nn
try:
    from transformers import LogitsProcessor
except ImportError:  # Core SPORA tests do not require the optional open-base stack.
    class LogitsProcessor:
        pass


class MemoryOutputAdapter(nn.Module):
    """Map native finite-memory evidence to a bounded vocabulary bias."""

    def __init__(self, value_count, vocab_size, rank=32, max_scale=8.0):
        super().__init__()
        if (type(value_count) is not int or value_count < 2 or type(vocab_size) is not int
                or vocab_size < 2 or type(rank) is not int or not 1 <= rank <= 256
                or isinstance(max_scale, bool) or not isinstance(max_scale, (int, float))
                or not math.isfinite(max_scale) or max_scale <= 0):
            raise ValueError('Invalid memory output dimensions or scale')
        self.value_count, self.vocab_size, self.rank = value_count, vocab_size, rank
        self.max_scale = float(max_scale)
        self.value_to_rank = nn.Linear(value_count, rank, bias=False)
        self.rank_to_vocab = nn.Linear(rank, vocab_size, bias=False)
        self.scale_logit = nn.Parameter(torch.tensor(-2.0))
        nn.init.zeros_(self.rank_to_vocab.weight)

    def forward(self, memory_logits):
        if (not isinstance(memory_logits, torch.Tensor) or memory_logits.ndim != 2
                or memory_logits.shape[-1] != self.value_count or not memory_logits.is_floating_point()
                or not bool(torch.isfinite(memory_logits).all())):
            raise ValueError('Finite memory logits with the configured value width required')
        weight = self.value_to_rank.weight
        probabilities = memory_logits.to(device=weight.device, dtype=torch.float32).softmax(-1).to(weight.dtype)
        hidden = torch.tanh(self.value_to_rank(probabilities))
        scale = self.max_scale * self.scale_logit.sigmoid()
        result = scale * self.rank_to_vocab(hidden)
        if result.shape != (memory_logits.shape[0], self.vocab_size) or not bool(torch.isfinite(result).all()):
            raise ValueError('Memory vocabulary bias must be finite and shape preserving')
        return result.to(device=memory_logits.device, dtype=memory_logits.dtype)

    def config_dict(self):
        return {'value_count': self.value_count, 'vocab_size': self.vocab_size,
                'rank': self.rank, 'max_scale': self.max_scale}


class MemorySequenceOutputAdapter(nn.Module):
    """Map finite-memory evidence to a bounded sequence of vocabulary biases."""

    format = 'spora-memory-sequence-output-adapter-v1'

    def __init__(self, value_count, vocab_size, max_tokens=4, rank=16, max_scale=8.0):
        super().__init__()
        if (type(value_count) is not int or value_count < 2
                or type(vocab_size) is not int or vocab_size < 2
                or type(max_tokens) is not int or not 1 <= max_tokens <= 32
                or type(rank) is not int or not 1 <= rank <= 256
                or isinstance(max_scale, bool) or not isinstance(max_scale, (int, float))
                or not math.isfinite(max_scale) or max_scale <= 0):
            raise ValueError('Invalid sequence memory output dimensions or scale')
        self.value_count, self.vocab_size = value_count, vocab_size
        self.max_tokens, self.rank = max_tokens, rank
        self.max_scale = float(max_scale)
        self.value_to_rank = nn.Linear(value_count, rank, bias=False)
        self.rank_to_sequence_vocab = nn.Parameter(torch.zeros(rank, max_tokens, vocab_size))
        self.scale_logit = nn.Parameter(torch.tensor(-2.0))

    def forward(self, memory_logits):
        if (not isinstance(memory_logits, torch.Tensor) or memory_logits.ndim != 2
                or memory_logits.shape[-1] != self.value_count
                or not memory_logits.is_floating_point()
                or not bool(torch.isfinite(memory_logits).all())):
            raise ValueError('Finite memory logits with the configured value width required')
        weight = self.value_to_rank.weight
        probabilities = memory_logits.to(device=weight.device, dtype=torch.float32).softmax(-1).to(weight.dtype)
        hidden = torch.tanh(self.value_to_rank(probabilities))
        bias = torch.einsum('br,rpt->bpt', hidden, self.rank_to_sequence_vocab)
        scale = self.max_scale * self.scale_logit.sigmoid()
        result = scale * bias
        expected_shape = (memory_logits.shape[0], self.max_tokens, self.vocab_size)
        if result.shape != expected_shape or not bool(torch.isfinite(result).all()):
            raise ValueError('Memory sequence vocabulary bias must be finite and shape preserving')
        return result.to(device=memory_logits.device, dtype=memory_logits.dtype)

    def config_dict(self):
        return {'format': self.format, 'value_count': self.value_count,
                'vocab_size': self.vocab_size, 'max_tokens': self.max_tokens,
                'rank': self.rank, 'max_scale': self.max_scale}


class MemoryQueryOutputAdapter(nn.Module):
    """Map memory evidence and the current question state to vocabulary bias."""

    format = 'spora-memory-query-output-adapter-v1'

    def __init__(self, value_count, hidden_width, vocab_size, rank=32, max_scale=8.0):
        super().__init__()
        if (type(value_count) is not int or value_count < 2
                or type(hidden_width) is not int or hidden_width < 1
                or type(vocab_size) is not int or vocab_size < 2
                or type(rank) is not int or not 1 <= rank <= 256
                or isinstance(max_scale, bool) or not isinstance(max_scale, (int, float))
                or not math.isfinite(max_scale) or max_scale <= 0):
            raise ValueError('Invalid query-conditioned memory output dimensions or scale')
        self.value_count, self.hidden_width, self.vocab_size = value_count, hidden_width, vocab_size
        self.rank, self.max_scale = rank, float(max_scale)
        self.question_norm = nn.LayerNorm(hidden_width)
        self.value_to_rank = nn.Linear(value_count, rank, bias=False)
        self.question_to_rank = nn.Linear(hidden_width, rank, bias=False)
        self.rank_to_vocab = nn.Linear(rank, vocab_size, bias=False)
        self.scale_logit = nn.Parameter(torch.tensor(-2.0))
        nn.init.zeros_(self.rank_to_vocab.weight)

    def forward(self, memory_logits, question_hidden):
        if (not isinstance(memory_logits, torch.Tensor) or memory_logits.ndim != 2
                or memory_logits.shape[-1] != self.value_count or not memory_logits.is_floating_point()
                or not isinstance(question_hidden, torch.Tensor) or question_hidden.ndim != 2
                or question_hidden.shape != (memory_logits.shape[0], self.hidden_width)
                or not question_hidden.is_floating_point()):
            raise ValueError('Memory evidence and question state shapes are incompatible')
        if (not bool(torch.isfinite(memory_logits).all())
                or not bool(torch.isfinite(question_hidden).all())):
            raise ValueError('Memory evidence and question state must be finite')
        weight = self.value_to_rank.weight
        probabilities = memory_logits.to(device=weight.device, dtype=torch.float32).softmax(-1).to(weight.dtype)
        memory_features = self.value_to_rank(probabilities)
        question = self.question_norm(question_hidden.to(device=weight.device, dtype=weight.dtype))
        question_features = self.question_to_rank(question)
        hidden = torch.tanh(memory_features + question_features)
        scale = self.max_scale * self.scale_logit.sigmoid()
        result = scale * self.rank_to_vocab(hidden)
        if result.shape != (memory_logits.shape[0], self.vocab_size) or not bool(torch.isfinite(result).all()):
            raise ValueError('Query-conditioned memory bias must be finite and shape preserving')
        return result.to(device=memory_logits.device, dtype=memory_logits.dtype)

    def config_dict(self):
        return {'format': self.format, 'value_count': self.value_count,
                'hidden_width': self.hidden_width, 'vocab_size': self.vocab_size,
                'rank': self.rank, 'max_scale': self.max_scale}


class MemoryOutputLogitsProcessor(LogitsProcessor):
    """Add one fixed memory bias to the first generation step in a call."""

    def __init__(self, adapter, memory_logits, gain=1.0):
        if not isinstance(adapter, MemoryOutputAdapter):
            raise ValueError('Memory output adapter required')
        if memory_logits.ndim != 2 or memory_logits.shape[0] < 1:
            raise ValueError('Batch memory logits required')
        if isinstance(gain, bool) or not isinstance(gain, (int, float)) or not math.isfinite(gain) or gain <= 0:
            raise ValueError('Memory output gain must be finite and positive')
        self.bias = adapter(memory_logits).detach()
        self.gain = float(gain)
        self._applied = False

    def __call__(self, input_ids, scores):
        if (scores.ndim != 2 or scores.shape[-1] != self.bias.shape[-1]
                or (self.bias.shape[0] != 1 and scores.shape[0] not in (1, self.bias.shape[0]))):
            raise ValueError('Generation scores and memory bias batch mismatch')
        if self._applied:
            return scores
        self._applied = True
        bias = self.bias if self.bias.shape[0] == scores.shape[0] else self.bias.expand(scores.shape[0], -1)
        return scores + self.gain * bias.to(device=scores.device, dtype=scores.dtype)


class MemoryQueryOutputLogitsProcessor(LogitsProcessor):
    """Apply a query-conditioned memory bias to the first generation step."""

    def __init__(self, adapter, memory_logits, question_hidden, gain=1.0):
        if not isinstance(adapter, MemoryQueryOutputAdapter):
            raise ValueError('Query-conditioned memory output adapter required')
        if memory_logits.ndim != 2 or memory_logits.shape[0] < 1:
            raise ValueError('Batch memory logits required')
        if isinstance(gain, bool) or not isinstance(gain, (int, float)) or not math.isfinite(gain) or gain <= 0:
            raise ValueError('Memory output gain must be finite and positive')
        self.bias = adapter(memory_logits, question_hidden).detach()
        self.gain = float(gain)
        self._applied = False

    def __call__(self, input_ids, scores):
        if (scores.ndim != 2 or scores.shape[-1] != self.bias.shape[-1]
                or (self.bias.shape[0] != 1 and scores.shape[0] not in (1, self.bias.shape[0]))):
            raise ValueError('Generation scores and query memory bias batch mismatch')
        if self._applied:
            return scores
        self._applied = True
        bias = self.bias if self.bias.shape[0] == scores.shape[0] else self.bias.expand(scores.shape[0], -1)
        return scores + self.gain * bias.to(device=scores.device, dtype=scores.dtype)


class MemorySequenceLogitsProcessor(LogitsProcessor):
    """Apply a continuous memory read one slot at a time after the supplied prefix."""

    def __init__(self, slot_bias, prefix_length):
        if (not isinstance(slot_bias, torch.Tensor) or slot_bias.ndim != 2 or not slot_bias.numel()
                or not slot_bias.is_floating_point() or not bool(torch.isfinite(slot_bias).all())):
            raise ValueError('Expected finite slot-by-vocabulary scores')
        if type(prefix_length) is not int or prefix_length < 1:
            raise ValueError('Expected a positive prefix length')
        self.slot_bias = slot_bias.detach().clone()
        self.prefix_length = prefix_length

    def __call__(self, input_ids, scores):
        if (input_ids.ndim != 2 or scores.ndim != 2 or input_ids.shape[0] != scores.shape[0]
                or scores.shape[1] != self.slot_bias.shape[1]):
            raise ValueError('Generation inputs and memory scores do not align')
        offset = input_ids.shape[1] - self.prefix_length
        if offset < 0:
            raise ValueError('Generation inputs are shorter than the memory prefix')
        if offset >= len(self.slot_bias):
            return scores
        bias = self.slot_bias[offset].to(device=scores.device, dtype=scores.dtype)
        return scores + bias


class EvidenceCopyLogitsProcessor(LogitsProcessor):
    """Interpolate model and evidence-token mass without forcing an answer."""

    def __init__(
        self,
        evidence_token_ids,
        vocab_size,
        *,
        target_mass=0.35,
        strength=8.0,
    ):
        try:
            ids = tuple(sorted(set(evidence_token_ids)))
        except TypeError as error:
            raise ValueError('Evidence token IDs must be integers') from error
        if (
            not ids
            or any(type(token_id) is not int for token_id in ids)
            or type(vocab_size) is not int
            or vocab_size < 1
            or ids[0] < 0
            or ids[-1] >= vocab_size
        ):
            raise ValueError('Evidence token IDs must fit the vocabulary')
        if (
            isinstance(target_mass, bool)
            or not isinstance(target_mass, (int, float))
            or not 0 < target_mass <= 1
            or isinstance(strength, bool)
            or not isinstance(strength, (int, float))
            or not math.isfinite(strength)
            or strength <= 0
        ):
            raise ValueError('Evidence copy target or strength is invalid')
        self.evidence_token_ids = ids
        self.vocab_size = vocab_size
        self.target_mass = float(target_mass)
        self.strength = float(strength)
        self.gates = []

    def __call__(self, input_ids, scores):
        if (
            scores.ndim != 2
            or scores.shape[1] != self.vocab_size
            or bool(torch.isnan(scores).any())
            or bool(torch.isposinf(scores).any())
        ):
            raise ValueError('Evidence copy scores are invalid')
        ids = torch.tensor(
            self.evidence_token_ids,
            dtype=torch.long,
            device=scores.device,
        )
        probabilities = scores.float().softmax(-1)
        evidence_mass = probabilities.index_select(1, ids).sum(-1)
        deficit = (
            (self.target_mass - evidence_mass)
            / self.target_mass
        ).clamp(0.0, 1.0)
        bias = (
            deficit[:, None]
            * self.strength
        ).to(dtype=scores.dtype)
        output = scores.clone()
        output[:, ids] += bias.expand(-1, len(ids))
        self.gates.extend(
            float(value)
            for value in deficit.detach().cpu().tolist()
        )
        return output
