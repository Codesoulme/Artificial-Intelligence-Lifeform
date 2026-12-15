"""A research-only readout for text, layout and two ordered catalog references."""

import torch
from torch.nn.functional import one_hot


MODES = ('text', 'row', 'col')


def _linear(x, y):
    # Materialize the project's dual ridge predictor as a small linear head.
    x = x.double()
    y = y.double()
    mean = x.mean(0)
    centered = x - mean
    scale = centered.square().mean().sqrt().clamp_min(1e-6)
    source = centered / scale
    system = source @ source.T + 0.1 * torch.eye(len(source), dtype=x.dtype)
    weight = source.T @ torch.linalg.solve(system, y - y.mean(0)) / scale
    return weight, y.mean(0) - mean @ weight


def fit(rows, features):
    if (not rows or features.ndim != 3 or features.shape[:2] != (len(rows), 5)
            or not torch.isfinite(features).all()):
        raise ValueError('Invalid training features')
    modes, actions, positions = [], [], []
    for i, row in enumerate(rows):
        labels = row['labels']
        selected = row['selected']
        mode = MODES.index(row['layout'])
        if (len(labels) != 4 or len(set(labels)) != 4 or len(selected) != (2 if mode else 0)
                or len(set(selected)) != len(selected)):
            raise ValueError('Invalid layout or selections')
        modes.append(mode)
        if mode:
            actions.append(i)
            positions.append([labels.index(label) for label in selected])
    if len(set(modes)) != len(MODES):
        raise ValueError('Missing mode examples')
    mode_w, mode_b = _linear(features[:, 0], one_hot(torch.tensor(modes), len(MODES)))
    targets = one_hot(torch.tensor(positions), 4).transpose(1, 2)
    controls = features[actions, 1:].double()
    centered = controls - controls.mean(1, keepdim=True)
    slot_w, slot_b = _linear(centered.flatten(0, 1), targets.flatten(0, 1))
    return dict(mode_w=mode_w, mode_b=mode_b, slot_w=slot_w, slot_b=slot_b)


def _residual(anchors, examples, targets):
    # Restrict writes to the complement of the protected training span.
    basis = torch.linalg.svd(anchors, full_matrices=False)
    directions = basis.Vh[basis.S > basis.S[0] * 1e-9]
    projected = examples - (examples @ directions.T) @ directions
    gram = projected @ projected.T
    ridge = gram.diag().mean().clamp_min(1e-6) * .01
    return projected.T @ torch.linalg.solve(
        gram + ridge * torch.eye(len(gram), dtype=gram.dtype), targets)


def feedback_head(parent, anchors, examples, corrections):
    if not corrections:
        return {name: value.clone() for name, value in parent.items()}
    if len(examples) != len(corrections) or any(r['layout'] not in ('row', 'col') for r in corrections):
        raise ValueError('Invalid UI feedback')
    anchors, examples = anchors.double(), examples.double()
    result = {name: value.clone() for name, value in parent.items()}
    mode = examples[:, 0] @ parent['mode_w'] + parent['mode_b']
    desired = torch.tensor([1. if r['layout'] == 'row' else -1. for r in corrections])
    result['direction'] = _residual(anchors[:, 0], examples[:, 0], desired - (mode[:, 1] - mode[:, 2]))

    def centered(x):
        controls = x[:, 1:]
        return (controls - controls.mean(1, keepdim=True)).flatten(0, 1)

    positions = torch.tensor([[row['labels'].index(label) for label in row['selected']]
                              for row in corrections])
    if positions.shape != (len(examples), 2) or (positions[:, 0] == positions[:, 1]).any():
        raise ValueError('Invalid UI feedback order')
    goals = one_hot(positions, 4).transpose(1, 2).flatten(0, 1)
    values = centered(examples)
    errors = goals - (values @ parent['slot_w'] + parent['slot_b'])
    result['slot_w'] += _residual(centered(anchors), values, errors)
    return result


def predict(head, features, labels):
    if features.ndim != 2 or len(features) != 5 or len(labels) != 4 or len(set(labels)) != 4:
        raise ValueError('Expected four unique controls')
    x = features.double()
    modes = x[0] @ head['mode_w'] + head['mode_b']
    scores = (x[1:] - x[1:].mean(0)) @ head['slot_w'] + head['slot_b']
    if not torch.isfinite(modes).all() or not torch.isfinite(scores).all():
        raise ValueError('Non-finite prediction')
    layout = MODES[int(modes.argmax())] if (modes == modes.max()).sum() == 1 else None
    if layout in ('row', 'col') and 'direction' in head:
        delta = x[0] @ head['direction']
        if not torch.isfinite(delta):
            raise ValueError('Non-finite direction')
        modes[1] += delta / 2
        modes[2] -= delta / 2
        layout = 'row' if modes[1] > modes[2] else 'col' if modes[2] > modes[1] else None
    slots = [labels[int(s.argmax())] if (s == s.max()).sum() == 1 else None for s in scores.T]
    valid = layout in ('row', 'col') and None not in slots and len(set(slots)) == 2
    selected = [] if layout == 'text' else slots if valid else None
    return dict(layout=layout, selected=selected, slots=slots, modes=modes.tolist(), scores=scores.tolist())
