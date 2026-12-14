"""Decode ordered intent changes from clause states without changing the fact store."""

from enum import IntEnum

from torch import nn


class DecisionEvent(IntEnum):
    IGNORE = 0
    PICK = 1
    DEFER_NAMED = 2
    DEFER_FOCUS = 3


class DecisionEventHead(nn.Module):
    def __init__(self, width, *, recurrent):
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 32), nn.GELU())
        self.history = nn.GRU(32, 32, batch_first=True) if recurrent else None
        self.output = nn.Linear(32, len(DecisionEvent))

    def forward(self, clauses):
        state = self.project(clauses)
        if self.history is not None:
            history, _ = self.history(state)
            state = state + history
        return self.output(state)


def current_decision(events, initial=None, focus=None, *, scoped=True):
    """Replay a decision stream whose candidates belong to one choice slot."""
    current = initial
    for event, target in events:
        if event == DecisionEvent.PICK and target is not None:
            current = target
            focus = target
        elif event == DecisionEvent.DEFER_NAMED and target is not None:
            if not scoped or current == target:
                current = None
        elif event == DecisionEvent.DEFER_FOCUS:
            if not scoped or focus is None or focus == current:
                current = None
    return current
