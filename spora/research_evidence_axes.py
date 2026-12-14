"""Small CPU-only heads for externally supplied, conditional evidence candidates."""
from collections import Counter, defaultdict
import torch
from torch import nn
from torch.nn import functional as F

AXES = {'source': ('user', 'system'), 'attitude': ('accept', 'reject', 'query', 'unknown'),
        'kind': ('request', 'assertion', 'proposal')}
ABSTAIN = '__uncertain__'


class EvidenceAxes(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.heads = nn.ModuleDict({axis: nn.Sequential(nn.LayerNorm(width), nn.Linear(width, hidden),
                                    nn.GELU(), nn.Linear(hidden, len(labels)))
                                    for axis, labels in AXES.items()})

    def forward(self, x):
        return {axis: head(x) for axis, head in self.heads.items()}


def train(head, x, targets, steps, batch_size, seed, lr):
    generator = torch.Generator(device='cpu').manual_seed(seed)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr)
    losses = []
    head.train()
    for _ in range(steps):
        indices = torch.randint(len(x), (min(batch_size, len(x)),), generator=generator)
        logits = head(x[indices])
        loss = sum(F.cross_entropy(logits[a], targets[a][indices]) for a in AXES)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    head.eval()
    return losses


def choose_threshold(probabilities, targets):
    """Maximize calibration utility: correct=1, error=0, abstain=0.5.

    Prefer no threshold on equal utility, then the smaller threshold. This rule
    is fixed before seeing dev; the resulting threshold is not a guarantee.
    """
    confidence, chosen = probabilities.max(dim=1)
    correct = chosen.eq(targets)
    candidates = [None] + sorted(set(float(x) for x in confidence)) + [1.000001]
    def utility(threshold):
        accepted = torch.ones_like(correct) if threshold is None else confidence.ge(threshold)
        return float(((correct & accepted).float() + (~accepted).float() * .5).sum())
    best = max(candidates, key=utility)
    return {'threshold': best, 'utility': utility(best), 'abstention_value': .5,
            'calibration_count': len(targets)}


def predictions(probabilities, threshold):
    confidence, index = probabilities.max(dim=1)
    return [ABSTAIN if threshold is not None and float(p) < threshold else int(i)
            for p, i in zip(confidence, index, strict=True)]


def evaluate(rows, predicted):
    n = len(rows)
    result = {'count': n, 'axes': {}, 'row_all_correct': 0,
              'query_as_accept': 0, 'system_as_user': 0, 'pairs': {}}
    flags = {}
    for axis, labels in AXES.items():
        values = [labels[p] if isinstance(p, int) else p for p in predicted[axis]]
        flags[axis] = [v == row[axis] for v, row in zip(values, rows, strict=True)]
        confusion = {gold: {label: 0 for label in (*labels, ABSTAIN)} for gold in labels}
        for row, value in zip(rows, values, strict=True):
            confusion[row[axis]][value] += 1
        result['axes'][axis] = {'correct': sum(flags[axis]), 'accuracy': sum(flags[axis]) / n,
                                'abstained': values.count(ABSTAIN), 'confusion': confusion}
    result['row_all_correct'] = sum(all(flags[a][i] for a in AXES) for i in range(n))
    result['row_accuracy'] = result['row_all_correct'] / n
    result['query_as_accept'] = result['axes']['attitude']['confusion']['query']['accept']
    result['system_as_user'] = result['axes']['source']['confusion']['system']['user']
    def group_metrics(field):
        groups = defaultdict(list)
        for i, row in enumerate(rows):
            if field in row:
                groups[row[field]].append(i)
        complete = [indices for indices in groups.values() if len(indices) >= 2]
        return {'groups_with_at_least_two_rows': len(complete),
                       'singleton_groups': sum(len(g) == 1 for g in groups.values()),
                       'rows_without_group_id': sum(field not in row for row in rows),
                       'group_sizes': dict(sorted(Counter(map(len, groups.values())).items())),
                       'axis_all_correct': {a: sum(all(flags[a][i] for i in group) for group in complete)
                                            for a in AXES},
                       'all_axes_all_rows_correct': sum(all(flags[a][i] for a in AXES for i in group)
                                                        for group in complete)}
    result['pairs'] = group_metrics('pair_id')
    result['attitude_groups'] = group_metrics('attitude_pair_id')
    return result
