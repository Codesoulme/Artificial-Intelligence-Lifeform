"""Decode multiple user actions from frozen token representations."""

from dataclasses import dataclass

import torch
from torch import nn


ACTS = ('ask', 'choose', 'reject', 'uncommitted')


@dataclass(frozen=True)
class ActionSpan:
    action: str
    start: int
    end: int


class UserActionSpans(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.input = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 48), nn.GELU())
        self.context = nn.Conv1d(48, 48, kernel_size=5, padding=2)
        self.tags = nn.Sequential(nn.GELU(), nn.Linear(48, 1 + 2 * len(ACTS)))

    def forward(self, tokens, valid):
        state = self.input(tokens).masked_fill(~valid.unsqueeze(-1), 0.)
        local = self.context(state.transpose(1, 2)).transpose(1, 2)
        return self.tags(state + local)


def encode_labels(offsets, spans):
    tags = [0] * len(offsets)
    groups = []
    for span in spans:
        positions = [i for i,(left,right) in enumerate(offsets) if left < span.end and right > span.start]
        if not positions or any(tags[i] for i in positions):
            raise ValueError('An action span is missing or overlaps another action in token space')
        begin = 1 + 2 * ACTS.index(span.action)
        for i in positions:
            tags[i] = begin if i == positions[0] else begin + 1
        groups.append(tuple(positions))
    return tags, groups


def decode_labels(tags, offsets):
    result = []
    active = False
    for tag, (left,right) in zip(tags, offsets, strict=True):
        if not tag:
            active = False
            continue
        action = ACTS[(tag-1)//2]
        previous = result[-1] if result else None
        if tag % 2 == 0 and active and previous.action == action:
            result[-1] = ActionSpan(action, previous.start, max(previous.end, right))
        else:
            result.append(ActionSpan(action, left, right))
        active = True
    return result


def action_probabilities(tag_probabilities):
    return torch.cat((tag_probabilities[..., :1], tag_probabilities[..., 1:].unflatten(-1, (len(ACTS),2)).sum(-1)), dim=-1)
