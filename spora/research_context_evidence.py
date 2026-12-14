"""Read-only paired evidence probe. No writes to the individual or the backbone."""

from dataclasses import dataclass
from datetime import date

import torch
from torch.nn import functional as F

from .research_version_timeline import effective_order


LABELS = ('alias', 'change', 'uncertain')
FIELDS = {'residence': '实际居住的房屋', 'occupation': '具体任职（含单位和职责）'}


@dataclass(frozen=True)
class Note:
    scope: tuple[str, str, str, str]
    effective: date
    observed: date
    text: str
    withdrawn: date | None = None

    def __post_init__(self):
        if (self.effective > self.observed or not self.text.strip() or
                (self.withdrawn is not None and self.withdrawn < self.observed)):
            raise ValueError('Invalid evidence interval')


def visible(scope, notes, *, as_of, known_by):
    items = [n for n in notes if n.scope == scope]
    positions = effective_order([(n.effective, n.observed) for n in items], as_of=as_of, known_by=known_by)
    # Mask after same-day supersession, so withdrawal cannot uncover an obsolete version.
    return tuple(items[i].text for i in positions if items[i].withdrawn is None or items[i].withdrawn > known_by)


def questions(scope, evidence, style):
    name, field, a, b = scope
    if style == 0:
        prefix = f'{name}的{FIELDS[field]}先登记为“{a}”，后来登记为“{b}”。'
        task = '根据当时的资料，第二次登记意味着什么？'
    elif style == 1:
        prefix = f'核对{FIELDS[field]}档案。{name}，原记录：{a}；后一次：{b}。'
        task = '这两条记录之间是什么关系？'
    else:
        raise ValueError('Unknown question style')
    labels = ('同一事实的两种写法', '实际情况发生变动', '现有信息不足以判断')
    for k in range(3):
        order = [(k + i) % 3 for i in range(3)]
        options = ''.join(f'{letter}：{labels[j]}。' for letter, j in zip('ABC', order))
        yield prefix + ''.join(evidence) + task + options + '选择 A、B 或 C。', order


def shift(x, blank):
    if x.shape != blank.shape or x.ndim != 1 or not torch.isfinite(x - blank).all():
        raise ValueError('Invalid evidence features')
    return F.normalize(x - blank, dim=0)


def fit(features, labels):
    """Small ridge readout from reviewed development examples; never center on test rows."""
    if (features.ndim != 2 or len(features) != len(labels) or set(labels) != set(LABELS)
            or not torch.isfinite(features).all() or (features.norm(dim=1) < 1e-6).any()):
        raise ValueError('Incomplete evidence training data')
    y = torch.tensor([LABELS.index(s) for s in labels])
    gram = features @ features.T
    dual = torch.linalg.solve(gram + 0.1 * torch.eye(len(y)), F.one_hot(y, 3).float())
    return dict(weight=features.T @ dual, examples=features, classes=y)


def predict(head, vector, native):
    if not torch.isfinite(native).all() or native.shape != (3,):
        raise ValueError('Invalid option scores')
    if vector.norm() < 1e-6:
        return dict(native=LABELS[native.argmax()], nearest='uncertain', learned='uncertain')
    nearest = (head['examples'] @ vector).argmax()
    return dict(native=LABELS[native.argmax()], nearest=LABELS[head['classes'][nearest]],
                learned=LABELS[(vector @ head['weight']).argmax()])


def metrics(groups):
    if not groups or any(set(g) != set(LABELS) or not set(g.values()) <= set(LABELS) for g in groups):
        raise ValueError('Incomplete contrast group')
    return dict(groups=len(groups), correct=sum(k == v for g in groups for k, v in g.items()),
                both=sum(g['alias'] == 'alias' and g['change'] == 'change' for g in groups),
                complete=sum(all(k == v for k, v in g.items()) for g in groups),
                false_write=sum(g['alias'] == 'change' for g in groups),
                missed=sum(g['change'] != 'change' for g in groups),
                unsupported_write=sum(g['uncertain'] == 'change' for g in groups),
                deferred_known=sum(g[k] == 'uncertain' for g in groups for k in LABELS[:2]),
                deferred_unknown=sum(g['uncertain'] == 'uncertain' for g in groups))
