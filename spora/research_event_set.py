"""Gold-condition event sets: a CPU-only proposal head and unordered matching.

One slot represents one event; each role has either one character span or none.
This module has no connection to personal memory or runtime event processing.
"""

from collections import Counter

import torch
from torch import nn
from torch.nn import functional as F


class EventSetHead(nn.Module):
    def __init__(self, width, roles, event_types, slots, projection=64, recurrent=48):
        super().__init__()
        if min(width, roles, event_types, slots, projection, recurrent) < 1 or slots > 8:
            raise ValueError('Positive dimensions and at most eight slots required')
        self.roles, self.slots = roles, slots
        self.project = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, projection), nn.GELU())
        self.kind = nn.Embedding(event_types, projection)
        self.combine = nn.Linear(3 * projection + 1, projection)
        self.context = nn.GRU(projection, recurrent, bidirectional=True, batch_first=True)
        self.slot = nn.Embedding(slots, 2 * recurrent)
        self.exist = nn.Linear(2 * recurrent, 2)
        self.boundary = nn.Linear(2 * recurrent, 2 * roles)
        self.absent = nn.Linear(2 * recurrent, 2 * roles)

    def forward(self, features, trigger, type_index):
        if features.device.type != 'cpu' or features.requires_grad or features.ndim != 2:
            raise ValueError('Expected detached CPU character features')
        if not 0 <= trigger[0] < trigger[1] <= len(features):
            raise ValueError('Invalid trigger span')
        chars = self.project(features.float())
        pooled = chars[trigger[0]:trigger[1]].mean(0).expand_as(chars)
        kind = self.kind(torch.tensor(type_index)).expand_as(chars)
        mark = chars.new_zeros((len(chars), 1))
        mark[trigger[0]:trigger[1]] = 1
        sequence, _ = self.context(torch.tanh(self.combine(torch.cat((chars, pooled, kind, mark), -1)))[None])
        states = torch.tanh(sequence[0][None, :, :] + self.slot.weight[:, None, :])
        summary = states.mean(1)
        boundary = self.boundary(states).reshape(self.slots, len(chars), self.roles, 2).permute(0, 2, 3, 1)
        absent = self.absent(summary).reshape(self.slots, self.roles, 2, 1)
        return self.exist(summary), torch.cat((boundary, absent), dim=-1)


def assignment(cost):
    """Minimum total rectangular assignment, rows are gold and columns slots."""
    rows, columns = cost.shape
    if rows > columns:
        raise ValueError('More gold events than slots')
    states = {0: (0.0, ())}
    for row in range(rows):
        following = {}
        for mask, (score, chosen) in states.items():
            for slot in range(columns):
                if mask & (1 << slot):
                    continue
                key = mask | (1 << slot)
                candidate = (score + float(cost[row, slot]), chosen + (slot,))
                if key not in following or candidate < following[key]:
                    following[key] = candidate
        states = following
    return min(states.values())[1] if rows else ()


def set_loss(head, example, present_weight=1.0):
    existence, boundary = head(example['features'], example['trigger'], example['type_index'])
    target = example['target']  # events x roles x 2; length means absent
    n = len(target)
    if n > head.slots or target.shape[1:] != (head.roles, 2):
        raise ValueError('Invalid event targets')
    log_exist = F.log_softmax(existence, -1)
    log_boundary = F.log_softmax(boundary, -1)
    empty = -log_exist[:, 0]
    costs = []
    for event in target:
        index = event[None, :, :, None].expand(head.slots, -1, -1, -1)
        per_role = -log_boundary.gather(-1, index).squeeze(-1).mean(2)
        present = event[:, 0] < len(example['features'])
        weights = torch.where(present, per_role.new_full((head.roles,), present_weight),
                              per_role.new_ones(head.roles))
        role_loss = (per_role * weights[None, :]).sum(1) / weights.sum()
        costs.append(-log_exist[:, 1] + role_loss)
    pairs = torch.stack(costs) if costs else empty.new_empty((0, head.slots))
    selected = assignment((pairs - empty[None, :]).detach())
    loss = empty.sum()
    for gold, slot in enumerate(selected):
        loss = loss - empty[slot] + pairs[gold, slot]
    return loss / head.slots


def fit(head, examples, steps, batch_size, seed, learning_rate, present_weight=1.0):
    if not examples or min(steps, batch_size) < 1 or learning_rate <= 0 or present_weight <= 0:
        raise ValueError('Invalid training settings')
    head.cpu().train()
    optim = torch.optim.AdamW(head.parameters(), lr=learning_rate)
    rng = torch.Generator().manual_seed(seed)
    losses = []
    for _ in range(steps):
        indices = torch.randperm(len(examples), generator=rng)[:batch_size].tolist()
        loss = torch.stack([set_loss(head, examples[i], present_weight) for i in indices]).mean()
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite loss')
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        losses.append(float(loss.detach()))
    head.eval()
    return losses


def predict(head, example, roles, threshold):
    with torch.inference_mode():
        existence, boundary = head(example['features'], example['trigger'], example['type_index'])
        probabilities = existence.softmax(-1)[:, 1]
        length = len(example['features'])
        events = []
        for slot in range(head.slots):
            if float(probabilities[slot]) < threshold:
                continue
            arguments = []
            for role_index, role in enumerate(roles):
                start_scores, end_scores = boundary[slot, role_index]
                # Jointly choose absent or a valid nonempty span, with inclusive end internally.
                scores = start_scores[:length, None] + end_scores[None, :length]
                scores = scores.masked_fill(torch.ones_like(scores, dtype=torch.bool).tril(-1), -torch.inf)
                best = int(scores.flatten().argmax())
                start, end = divmod(best, length)
                if scores[start, end] > start_scores[length] + end_scores[length]:
                    arguments.append((role, start, end + 1))
            events.append(tuple(sorted(arguments)))
        return events


def measure(gold, predicted):
    """Count exact events and arguments under one-to-one maximum-overlap pairing."""
    exact = sum((Counter(gold) & Counter(predicted)).values())
    # Pad with dummy slots so every gold event can be assigned.
    width = max(len(gold), len(predicted))
    costs = torch.zeros((len(gold), width))
    for i, g in enumerate(gold):
        for j, p in enumerate(predicted):
            costs[i, j] = -len(set(g) & set(p))
    pairs = assignment(costs)
    correct = sum(len(set(gold[i]) & set(predicted[j])) for i, j in enumerate(pairs) if j < len(predicted))
    return {'groups': 1, 'gold_events': len(gold), 'predicted_events': len(predicted),
            'exact_events': exact, 'gold_arguments': sum(map(len, gold)),
            'predicted_arguments': sum(map(len, predicted)), 'matched_arguments': correct,
            'exact_sets': int(Counter(gold) == Counter(predicted)),
            'correct_event_count': int(len(gold) == len(predicted)),
            'empty_output_groups': int(not predicted)}
