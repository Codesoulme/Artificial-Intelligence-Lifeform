"""Learn draft actions and bind a referenced role using session-state features."""

import torch
from torch import nn
from torch.nn import functional as F


ACTIONS = ('none', 'stage', 'confirm', 'confirm_one', 'retract')
TARGETED = ('stage', 'confirm_one')


class DraftSemanticActions(nn.Module):
    def __init__(self, hidden_width, role_features=5, width=48):
        super().__init__()
        self.turn = nn.Linear(hidden_width * 2, width)
        self.address = nn.Linear(role_features, width, bias=False)
        self.intent = nn.Linear(width, len(ACTIONS))
        self.target = nn.Linear(width, len(TARGETED), bias=False)

    def forward(self, turn, roles):
        query = self.turn(turn.float())
        addresses = self.address(roles.float())
        combined = F.gelu(query[:, None] + addresses)
        intent = self.intent(F.gelu(query + addresses.mean(1)))
        targets = self.target(combined).transpose(1, 2)
        return intent, targets


class FactorizedDraftActions(DraftSemanticActions):
    """Model permission, update direction and confirmation scope separately.

    The joint log probabilities are ordered like ACTIONS. No direction is
    supervised on a withheld turn, and scope is supervised only on approval.
    """
    def __init__(self, hidden_width, role_features=5, width=48):
        super().__init__(hidden_width, role_features, width)
        del self.intent
        self.authority = nn.Linear(width, 2)
        self.direction = nn.Linear(width, 3)
        self.scope = nn.Linear(width, 2)

    def components(self, turn, roles):
        query = self.turn(turn.float())
        addresses = self.address(roles.float())
        shared = F.gelu(query + addresses.mean(1))
        targets = self.target(F.gelu(query[:, None] + addresses)).transpose(1, 2)
        return self.authority(shared), self.direction(shared), self.scope(shared), targets

    def forward(self, turn, roles):
        authority, direction, scope, targets = self.components(turn, roles)
        withheld, authorized = F.log_softmax(authority, dim=-1).unbind(-1)
        stage, approve, retract = F.log_softmax(direction, dim=-1).unbind(-1)
        whole, single = F.log_softmax(scope, dim=-1).unbind(-1)
        actions = torch.stack((withheld, authorized + stage, authorized + approve + whole,
                               authorized + approve + single, authorized + retract), dim=-1)
        return actions, targets
