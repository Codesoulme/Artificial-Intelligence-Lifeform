"""Score draft identity separately from whether a turn contains a decision."""

from dataclasses import dataclass

import torch
from torch import nn


class DraftScopeScorer(nn.Module):
    """Compare one utterance with every scope using shared pair weights."""

    def __init__(self, hidden, width=48):
        super().__init__()
        self.mention = nn.Linear(hidden, width)
        self.description = nn.Linear(hidden, width)
        self.compare = nn.Sequential(nn.Linear(3 * width + 2, width), nn.GELU(), nn.Linear(width, 1))
        self.unknown = nn.Linear(width, 1)

    def forward(self, turn, draft_descriptions, matches):
        mention = self.mention(turn.float())
        description = self.description(draft_descriptions.float())
        repeated = mention.unsqueeze(1).expand_as(description)
        pairs = torch.cat((repeated, description, repeated * description, matches.float()), dim=-1)
        logits = self.compare(pairs).squeeze(-1)
        return torch.cat((logits, self.unknown(mention)), dim=-1)


@dataclass(frozen=True)
class BoundDraftDecision:
    """Authorization tied to the exact draft revision that supplied its evidence."""
    handle: str
    operation: str

    def apply(self, book):
        if self.operation == 'confirm':
            return book.confirm(self.handle)
        if self.operation == 'retract':
            book.retract(self.handle)
            return ()
        raise ValueError('A bound draft decision must confirm or retract')
