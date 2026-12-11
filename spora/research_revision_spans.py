"""Token-span extraction for bounded role and transfer working state."""

from dataclasses import dataclass

import torch
from torch import nn


SPAN_TYPES = ('person', 'task', 'item', 'trigger')


@dataclass(frozen=True)
class RevisionSpan:
    kind: str
    start: int
    end: int


class RevisionSpanTagger(nn.Module):
    def __init__(self, width, hidden=64):
        super().__init__()
        self.input = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, hidden), nn.GELU())
        self.context = nn.Conv1d(hidden, hidden, kernel_size=5, padding=2)
        self.tags = nn.Sequential(nn.GELU(), nn.Linear(hidden, 1 + 2 * len(SPAN_TYPES)))

    def forward(self, features, valid):
        state = self.input(features.float()).masked_fill(~valid.unsqueeze(-1), 0.)
        local = self.context(state.transpose(1, 2)).transpose(1, 2)
        return self.tags(state + local)


def encode_char_labels(text, spans):
    labels = [0] * len(text)
    for span in spans:
        if (span.kind not in SPAN_TYPES or not 0 <= span.start < span.end <= len(text)
                or any(labels[span.start:span.end])):
            raise ValueError('A revision span is invalid or overlaps another span')
        begin = 1 + 2 * SPAN_TYPES.index(span.kind)
        for position in range(span.start, span.end):
            labels[position] = begin if position == span.start else begin + 1
    return labels


def decode_char_labels(labels, text):
    result = []
    active = False
    for position, (tag, _) in enumerate(zip(labels, text, strict=True)):
        if not tag:
            active = False
            continue
        kind = SPAN_TYPES[(tag - 1) // 2]
        previous = result[-1] if result else None
        if tag % 2 == 0 and active and previous.kind == kind and previous.end == position:
            result[-1] = RevisionSpan(kind, previous.start, position + 1)
        else:
            result.append(RevisionSpan(kind, position, position + 1))
        active = True
    return result
