"""Compose token-position probes for an attribution upper-bound diagnostic."""
import re

import torch
from torch.nn import functional as F

from .research_evidence_owner import fit_roles
from .research_role_spans import spans


SLOTS = ('first_person', 'second_person', 'item', 'question_end')


def select_clause(statement, item, question):
    candidates = [(start, stop, text) for start, stop, text in spans(statement) if item in text]
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        return None
    if re.search(r'第一次|最初|先前', question):
        return candidates[0]
    if re.search(r'第二次|后来|后一次|随后', question):
        return candidates[1] if len(candidates) > 1 else None
    return None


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
