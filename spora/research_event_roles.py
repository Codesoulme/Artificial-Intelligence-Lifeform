"""Experimental character-level event span head over frozen decoder features.

This module proposes spans only. It does not identify a person's persistent
memory address, resolve coreference, judge factuality, or write to memory.
"""

import torch
from torch import nn
from torch.nn import functional as F


class EventRoleSpanHead(nn.Module):
    """Predict independent BIO tags per supplied role, including trigger.

    Independent classifiers allow a character to participate in several roles.
    Role-specific decoding is still unable to associate arguments with one of
    several events of the same type in a sentence.
    """

    def __init__(self, width: int, roles: int, projection: int = 64, recurrent: int = 48,
                 position_features: int = 0):
        super().__init__()
        if width < 1 or roles < 1 or projection < 1 or recurrent < 1:
            raise ValueError('All dimensions must be positive')
        self.roles = roles
        self.project = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, projection), nn.GELU())
        self.context = nn.GRU(projection, recurrent, bidirectional=True, batch_first=True)
        self.classify = nn.Linear(2 * recurrent, 3 * roles)
        if position_features < 0:
            raise ValueError('Position feature width cannot be negative')
        self.position = nn.Linear(position_features, projection, bias=False) if position_features else None

    def forward(self, hidden: torch.Tensor, lengths: list[int],
                position: torch.Tensor | None = None) -> torch.Tensor:
        if hidden.ndim != 3 or len(lengths) != hidden.shape[0]:
            raise ValueError('Expected batch, character and feature dimensions with one length per row')
        if any(length < 1 or length > hidden.shape[1] for length in lengths):
            raise ValueError('Invalid character length')
        if (position is None) != (self.position is None):
            raise ValueError('Position features must match the configured head')
        encoded = self.project(hidden.float())
        if position is not None:
            if position.shape != (*hidden.shape[:2], self.position.in_features):
                raise ValueError('Position features must match the character sequence')
            encoded = encoded + self.position(position.float())
        packed = nn.utils.rnn.pack_padded_sequence(encoded, lengths, batch_first=True, enforce_sorted=False)
        packed, _ = self.context(packed)
        contextual, _ = nn.utils.rnn.pad_packed_sequence(packed, batch_first=True, total_length=hidden.shape[1])
        return self.classify(contextual).reshape(*hidden.shape[:2], self.roles, 3)


def decode_role_spans(text: str, scores: torch.Tensor, role_names: list[str]) -> list[dict]:
    """Return character-offset proposals; BIO score is not a calibrated confidence."""
    if scores.ndim != 3 or tuple(scores.shape) != (len(text), len(role_names), 3):
        raise ValueError('Scores must match text characters, role names, and three BIO tags')
    if len(set(role_names)) != len(role_names):
        raise ValueError('Role names must be distinct')
    probs = scores.float().softmax(dim=-1)
    tags = probs.argmax(dim=-1)
    spans = []
    for role_index, role in enumerate(role_names):
        begin = None
        values = []
        for position in range(len(text) + 1):
            tag = int(tags[position, role_index]) if position < len(text) else 0
            if begin is not None and tag != 2:
                spans.append({'role': role, 'start': begin, 'end': position,
                              'text': text[begin:position], 'min_token_probability': min(values)})
                begin, values = None, []
            if position < len(text) and tag:
                if begin is None:
                    begin = position
                values.append(float(probs[position, role_index, tag]))
    return spans


def fit_event_role_head(head: EventRoleSpanHead, features: torch.Tensor, lengths: list[int],
                        targets: torch.Tensor, *, steps: int, seed: int, batch_size: int = 8,
                        learning_rate: float = 0.001, role_weight: float = 4.0,
                        position: torch.Tensor | None = None) -> list[float]:
    """Fit on explicitly provided training rows; callers own all split and provenance checks.

    Targets have shape (batch, characters, roles) with O/B/I coded 0/1/2 and
    -100 for padding or a role that is unannotated. Features stay on CPU, so
    this does not allocate the frozen language model during optimization.
    """
    if features.device.type != 'cpu' or targets.device.type != 'cpu':
        raise ValueError('Store input features and targets on CPU')
    if position is not None and (position.device.type != 'cpu' or position.shape[:2] != features.shape[:2]):
        raise ValueError('Position features must match the CPU feature batch')
    if features.ndim != 3 or targets.shape != (*features.shape[:2], head.roles):
        raise ValueError('Target dimensions must match feature rows and role count')
    if len(lengths) != features.shape[0] or not lengths or steps < 1 or batch_size < 1:
        raise ValueError('Expected nonempty rows, positive steps, and one length per row')
    if any(length < 1 or length > features.shape[1] for length in lengths):
        raise ValueError('Invalid length')
    if not bool(((targets == -100) | ((targets >= 0) & (targets <= 2))).all()):
        raise ValueError('Targets must contain O/B/I or -100')
    if any(bool((targets[row, length:] != -100).any()) for row, length in enumerate(lengths)):
        raise ValueError('Padded character positions must be ignored')
    if learning_rate <= 0 or role_weight <= 0:
        raise ValueError('Loss weight and learning rate must be positive')
    head.train()
    optimizer = torch.optim.AdamW(head.parameters(), lr=learning_rate)
    rng = torch.Generator(device='cpu').manual_seed(seed)
    weights = torch.tensor([1., role_weight, role_weight], device=next(head.parameters()).device)
    history = []
    for _ in range(steps):
        indices = torch.randperm(len(lengths), generator=rng)[:batch_size]
        selected_lengths = [lengths[int(index)] for index in indices]
        width = max(selected_lengths)
        device = weights.device
        x = features[indices, :width].to(device)
        y = targets[indices, :width].to(device)
        if not bool((y != -100).any()):
            raise ValueError('Selected batch has no annotated labels')
        batch_position = None if position is None else position[indices, :width].to(device)
        logits = head(x, selected_lengths, batch_position)
        loss = F.cross_entropy(logits.flatten(0, 2), y.reshape(-1), weight=weights, ignore_index=-100)
        if not bool(torch.isfinite(loss)):
            raise RuntimeError('Non-finite role training loss')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach().cpu()))
    head.eval()
    return history
