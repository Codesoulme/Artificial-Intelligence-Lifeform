"""Compose token-position probes for an attribution upper-bound diagnostic."""
import torch
from torch.nn import functional as F

from .research_evidence_owner import fit_roles


SLOTS = ('first_person', 'second_person', 'item', 'question_end')


def compose(views):
    if views.ndim != 3 or views.shape[1] != len(SLOTS) or not torch.isfinite(views).all():
        raise ValueError('Expected four finite slot vectors')
    normalized = F.normalize(views.float(), dim=-1)
    return normalized.flatten(1)


def fit(views, labels):
    return fit_roles(compose(views), labels)


def predict(views, head):
    return (compose(views) @ head).argmax(-1)


def invariance(rows, pred):
    result = {}
    for form in ('active', 'passive', 'recipient_first', 'nominal'):
        indexes = [i for i, row in enumerate(rows) if row['form'] == form]
        result[form] = dict(correct=sum(pred[i] == rows[i]['label'] for i in indexes),
                             count=len(indexes))
    return result
