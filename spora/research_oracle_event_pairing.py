"""Event-level scoring for supplied, gold role spans; isolated research only."""

from collections import Counter
from itertools import product
import math

import torch
from torch import nn
from torch.nn import functional as F

from scripts.audit_spora_oracle_candidate_baselines import measure


def enumerate_events(events, limit):
    """All nonempty role-unique subsets of the supplied nodes, bounded before enumeration."""
    nodes = sorted({node for event in events for node in event})
    by_role = {}
    for node in nodes:
        by_role.setdefault(node[0], []).append(node)
    count = math.prod(len(v) + 1 for v in by_role.values()) - 1
    meta = {'nodes': nodes, 'candidate_count': count,
            'rule': 'nonempty; at most one span per role; no semantic filter'}
    if any(not event for event in events):
        return None, meta | {'status': 'indeterminate', 'reason': 'empty_gold_event'}
    if count > limit:
        return None, meta | {'status': 'indeterminate', 'reason': 'candidate_limit'}
    candidates = [tuple(sorted(x for x in choice if x is not None))
                  for choice in product(*[[None, *v] for v in by_role.values()])
                  if any(x is not None for x in choice)]
    gold = set(events)
    if not gold.issubset(candidates):
        return None, meta | {'status': 'indeterminate', 'reason': 'gold_not_representable'}
    return sorted(candidates), meta | {'status': 'enumerated', 'reason': None}


class PairingHead(nn.Module):
    """Score complete candidates using shared node representations and trigger context."""
    def __init__(self, width, roles, types, hidden=64):
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, hidden), nn.GELU())
        self.role = nn.Embedding(roles, hidden)
        self.kind = nn.Embedding(types, hidden)
        self.score = nn.Sequential(nn.Linear(hidden * 4 + 1, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, features, trigger, nodes, candidates, roles, type_index):
        if features.device.type != 'cpu' or features.requires_grad:
            raise ValueError('Expected detached CPU features')
        chars = self.project(features.float())
        trigger_state = chars[trigger[0]:trigger[1]].mean(0)
        states = {node: chars[node[1]:node[2]].mean(0) +
                  self.role(torch.tensor(roles[node[0]])) for node in nodes}
        kind = self.kind(torch.tensor(type_index))
        outputs = []
        for candidate in candidates:
            stack = torch.stack([states[node] for node in candidate])
            outputs.append(self.score(torch.cat((stack.mean(0), stack.max(0).values,
                                                 trigger_state, kind,
                                                 chars.new_tensor([len(candidate) / len(nodes)])))))
        return torch.cat(outputs)


def fit(head, examples, steps, batch_size, seed, learning_rate):
    optimizer = torch.optim.AdamW(head.parameters(), lr=learning_rate)
    rng = torch.Generator().manual_seed(seed)
    losses = []
    head.train()
    for _ in range(steps):
        selected = torch.randperm(len(examples), generator=rng)[:batch_size].tolist()
        batch = []
        for i in selected:
            e = examples[i]
            scores = head(e['features'], e['trigger'], e['nodes'], e['candidates'], e['roles'], e['type_index'])
            # Unannotated combinations are contrastive assumptions, not verified negatives.
            target = scores.new_tensor([float(c in e['gold']) for c in e['candidates']])
            batch.append(F.binary_cross_entropy_with_logits(scores, target))
        loss = torch.stack(batch).mean()
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite loss')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    head.eval()
    return losses


def predict(scores, candidates, threshold, count=None):
    if count is None:
        return [c for c, score in zip(candidates, scores) if score >= threshold]
    order = sorted(range(len(candidates)), key=lambda i: (-scores[i], candidates[i]))
    return [candidates[i] for i in order[:count]]


def baseline(candidates, count=None):
    # Prefer the largest combinations; deterministic lexical tie break.
    order = sorted(candidates, key=lambda c: (-len(c), c))
    if count is not None:
        return order[:count]
    # A deterministic count-free baseline: all inclusion-maximal combinations.
    return [c for c in order if not any(set(c) < set(other) for other in order)]


def metrics(groups, predictions):
    totals = Counter()
    for group, predicted in zip(groups, predictions, strict=True):
        totals.update(measure(group['events'], predicted))
    result = dict(totals)
    for label, n, d in [('event_precision', 'exact_events', 'predicted_events'),
                        ('event_recall', 'exact_events', 'gold_events'),
                        ('argument_precision', 'matched_arguments', 'predicted_arguments'),
                        ('argument_recall', 'matched_arguments', 'gold_arguments'),
                        ('set_accuracy', 'exact_sets', 'groups'),
                        ('event_count_accuracy', 'correct_event_count', 'groups')]:
        result[label] = totals[n] / totals[d] if totals[d] else None
    for prefix in ('event', 'argument'):
        p, r = result[prefix + '_precision'], result[prefix + '_recall']
        result[prefix + '_f1'] = (2 * p * r / (p + r) if p is not None and r is not None and p + r else
                                  0.0 if p is not None and r is not None else None)
    return result
