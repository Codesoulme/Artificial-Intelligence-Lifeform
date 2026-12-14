"""Isolated trigger-conditioned character span proposals; no persistence integration."""

import torch
from torch import nn
from torch.nn import functional as F

from spora.research_event_roles import decode_role_spans


class TriggerRoleHead(nn.Module):
    """Independent BIO tags per role, conditioned on a gold trigger and event type."""

    def __init__(self, width, roles, event_types, projection=64, recurrent=48):
        super().__init__()
        if min(width, roles, event_types, projection, recurrent) < 1:
            raise ValueError('Dimensions must be positive')
        self.roles = roles
        self.project = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, projection), nn.GELU())
        self.event_type = nn.Embedding(event_types + 1, projection)  # zero is unknown
        self.combine = nn.Linear(3 * projection + 1, projection)
        self.context = nn.GRU(projection, recurrent, bidirectional=True, batch_first=True)
        self.classify = nn.Linear(2 * recurrent, 3 * roles)

    def forward(self, hidden, trigger, event_type):
        if hidden.ndim != 2 or not 0 <= trigger[0] < trigger[1] <= hidden.shape[0]:
            raise ValueError('Trigger must be a nonempty character span in the features')
        chars = self.project(hidden.float())
        pooled = chars[trigger[0]:trigger[1]].mean(dim=0).expand_as(chars)
        kind = self.event_type(torch.tensor(event_type, device=hidden.device)).expand_as(chars)
        indicator = chars.new_zeros((len(chars), 1))
        indicator[trigger[0]:trigger[1]] = 1
        combined = torch.tanh(self.combine(torch.cat((chars, pooled, kind, indicator), dim=-1)))
        contextual, _ = self.context(combined.unsqueeze(0))
        return self.classify(contextual[0]).reshape(len(chars), self.roles, 3)


def fit_trigger_roles(head, examples, *, steps, seed, batch_size=4, learning_rate=0.001,
                      positive_weight=4.0):
    """Train only the small CPU head on detached per-sentence CPU features."""
    if not examples or min(steps, batch_size) < 1 or learning_rate <= 0 or positive_weight <= 0:
        raise ValueError('Nonempty examples and positive training settings required')
    head.cpu().train()
    optimizer = torch.optim.AdamW(head.parameters(), lr=learning_rate)
    generator = torch.Generator().manual_seed(seed)
    weights = torch.tensor([1., positive_weight, positive_weight])
    losses = []
    for _ in range(steps):
        indices = torch.randperm(len(examples), generator=generator)[:batch_size]
        batch_losses = []
        for i in indices.tolist():
            example = examples[i]
            features, target = example['features'], example['target']
            if features.device.type != 'cpu' or features.requires_grad or target.shape != (len(features), head.roles):
                raise ValueError('Expected detached CPU features and aligned targets')
            logits = head(features, example['trigger'], example['type_index'])
            batch_losses.append(F.cross_entropy(logits.reshape(-1, 3), target.reshape(-1), weight=weights))
        loss = torch.stack(batch_losses).mean()
        if not bool(torch.isfinite(loss)):
            raise RuntimeError('Non-finite loss')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    head.eval()
    return losses


def propose_trigger_roles(head, features, text, trigger, type_index, roles):
    """Return zero or more original-character candidates, with no acceptance claim."""
    if len(text) != len(features):
        raise ValueError('Character features must match the original text exactly')
    with torch.inference_mode():
        return decode_role_spans(text, head(features, trigger, type_index), roles)
