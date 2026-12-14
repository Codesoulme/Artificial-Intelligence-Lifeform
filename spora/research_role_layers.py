"""Counterbalanced attribution probes. Labels refer to mention order, never literal names."""
from itertools import product

import torch

from .research_evidence_owner import fit_roles


LAYERS = (6, 10, 14, 18, 22, 24)
VIEWS = ('mean', 'last', 'boundary', 'query')
KEYS = tuple(f'{layer}:{view}' for layer in LAYERS for view in VIEWS)
SUFFIX = '\n这项信息属于谁？'


def crossed(frames, topics):
    """Rows: frame, topic, length, name order, assignment, query."""
    if len(set(topics)) != 2:
        raise ValueError('Need two different topics')
    for pattern, a, b, unspecified in frames:
        if any(pattern.count('{'+key+'}') != 1 for key in ('x', 'y', 'a', 'b', 'q', 'topic')):
            raise ValueError('Expected two people, two attributes, one query and one topic')
        for topic, prefix, names, flip, q in product(topics, ('', '按照本次登记的统一要求，'),
                                                       ('甲乙', '乙甲'), range(2), range(3)):
            pair = (a, b)
            text = prefix + pattern.format(x=names[0], y=names[1], a=pair[flip], b=pair[1-flip],
                                           q=(a, b, unspecified)[q], topic=topic)
            if ''.join(c for c in text if c in '甲乙') != names:
                raise ValueError('Unexpected mention order')
            yield text, 2 if q == 2 else q ^ flip


def paired(labels, predictions):
    y = torch.tensor(labels).reshape(-1, 2, 2, 2, 2, 3)
    p = torch.tensor(predictions).reshape_as(y)
    if not (y == torch.tensor([[0, 1, 2], [1, 0, 2]])).all():
        raise ValueError('Incomplete factorial or wrong label order')
    ok = y == p
    return dict(correct=int(ok.sum()), requested=int(ok[..., :2].all(-1).sum()),
                rebound=int(ok[..., :2].all(-2).sum()), square=int(ok[..., :2].all(-1).all(-1).sum()),
                invented=int((~ok[..., 2]).sum()), missed=int((p[..., :2] == 2).sum()),
                topic_flips=int((p[:, 0] != p[:, 1]).sum()),
                length_flips=int((p[:, :, 0] != p[:, :, 1]).sum()),
                name_flips=int((p[:, :, :, 0] != p[:, :, :, 1]).sum()))


def select(scores):
    def rank(key):
        s = scores[key]
        return s['square'], -s['invented'], s['correct'], -s['name_flips']

    return max(KEYS, key=rank)


def fit(x, labels):
    # Same regularization and normalization for every position; no validation rows.
    return torch.stack([fit_roles(view, labels) for view in x.transpose(0, 1)])
