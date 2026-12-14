"""Use addressed condition evidence to change the decoder's ordinary reply."""

from contextlib import contextmanager
from contextvars import ContextVar

import torch
from torch import nn

from .research_condition_evidence import ConditionStatus
from .research_evidence_qualification import Assessment


_ACTIVE = ContextVar('spora_condition_reply', default=None)


class ConditionReplyBridge(nn.Module):
    """Inject the latest condition assessment before the frozen vocabulary projection."""

    def __init__(self, hidden, width=24, *, use_query=True, positions=1):
        super().__init__()
        if type(positions) is not int or positions < 1:
            raise ValueError('The reply must have at least one condition position')
        self.positions = positions
        self.query = nn.Linear(hidden, width, bias=False) if use_query else None
        self.assessments = nn.Embedding(len(Assessment) * positions, width)
        self.output = nn.Linear(width, hidden, bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(self, hidden, assessment, *, start=0):
        if self.positions > 1 and start >= self.positions:
            return hidden
        phases = None
        if self.positions > 1:
            phases = torch.arange(start, start + hidden.shape[-2], device=hidden.device)
            assessment = assessment * self.positions + phases.clamp_max(self.positions - 1)
        mixed = self.assessments(assessment)
        if self.query is not None:
            mixed = mixed + self.query(hidden.to(self.query.weight.dtype))
        delta = self.output(mixed.tanh()).to(hidden.dtype)
        if phases is not None:
            delta = delta.masked_fill((phases >= self.positions).unsqueeze(-1), 0)
        return hidden + delta

    @staticmethod
    def read(state, address):
        current = state.current(*address)
        if current == ConditionStatus.VERIFIED:
            return Assessment.VERIFIED
        if current == ConditionStatus.DENIED:
            return Assessment.DENIED
        latest = Assessment(int(state.assessment[address]))
        return Assessment.RETRACTED if latest is Assessment.RETRACTED else Assessment.UNVERIFIED

    @contextmanager
    def active(self, projection, state, address):
        if address is None:
            yield
            return
        scope = object()
        assessment = torch.tensor(int(self.read(state, address)), device=self.assessments.weight.device)
        position = 0

        def transform(_projection, arguments):
            nonlocal position
            if _ACTIVE.get() is scope:
                hidden = arguments[0]
                if self.positions > 1 and hidden.shape[-2] != 1:
                    raise ValueError('Position-scoped condition reads need one projected token per generation step')
                changed = self(hidden, assessment, start=position)
                position += hidden.shape[-2]
                return (changed, *arguments[1:])
            return None

        token = _ACTIVE.set(scope)
        handle = projection.register_forward_pre_hook(transform)
        try:
            yield
        finally:
            handle.remove()
            _ACTIVE.reset(token)
