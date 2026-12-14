"""Isolated sparse residuals for reviewed changes to a relation, never fact authority."""

from collections import defaultdict
from dataclasses import dataclass
from os.path import commonprefix

import torch
from torch.nn import functional as F

from .research_address_coordinates import coordinate_signal
from .research_admission_learning import adapted_margin
from .research_relation_chain import encode_associations
from .research_ttt_ntp import LowRankFastWeight


def edit_key(field, a, b):
    """Remove shared ends. Preserve the entire changed span, including internal matches."""
    if not all(isinstance(v, str) and v.strip() for v in (field, a, b)):
        raise ValueError('Missing field or value')
    if a == b or coordinate_signal(field, a, b) is not None:
        return None
    left = len(commonprefix((a, b)))
    right = len(commonprefix((a[left:][::-1], b[left:][::-1])))
    if not left and not right:
        return None
    return (field, *sorted((a[left:len(a)-right], b[left:len(b)-right])))


@dataclass(frozen=True)
class ReviewedPair:
    receipt: str
    field: str
    before: str
    after: str
    label: str
    feature: torch.Tensor


def reviewed_pairs(trace, observations):
    """Join frozen features to live reviews, never to the observation's predicted label."""
    result = []
    for receipt, (field, before, after, feature) in observations.items():
        review, status = trace.receipts[receipt]
        if status not in ('linked', 'confirmed') or review['source'] != 'user_confirmation':
            raise ValueError('Expected an explicit successful review')
        proposal, _ = trace.receipts[review['reference']]
        address = review['entity'], review['relation']
        original = next((v for v in trace.history[address] if v.event == proposal['reference']), None)
        if (not original or original.value != before or after != proposal['value'] or field != address[1]
                or (proposal['entity'], proposal['relation']) != address):
            raise ValueError('Feature values do not match reviewed history')
        if status == 'linked':
            if trace.evidence(*address, after) != receipt:
                continue
            label = 'alias'
        else:
            if trace.current(*address).event != receipt:
                continue
            label = 'change'
        result.append(ReviewedPair(receipt, field, before, after, label, feature))
    return result


def _context(head, feature):
    if (feature.shape != head['midpoint'].shape or feature.ndim != 1 or not torch.isfinite(feature).all()
            or not torch.isclose(feature.norm(), feature.new_tensor(1.), atol=1e-5)):
        raise ValueError('Expected one normalized hidden state')
    x = F.normalize(feature - head['midpoint'], dim=0)
    # One constant coordinate shares a bias only inside this edit class.
    return F.normalize(torch.cat((x, x.new_ones(1))), dim=0)


def fit_local(heads, pairs, *, reverse=False):
    groups = defaultdict(list)
    seen = set()
    for pair in pairs:
        if pair.receipt in seen or not pair.receipt or pair.label not in ('alias', 'change'):
            raise ValueError('Duplicate or unsupported review')
        seen.add(pair.receipt)
        key = edit_key(pair.field, pair.before, pair.after)
        if key:
            groups[key].append(pair)
    packet = {}
    for key, rows in groups.items():
        head = heads[key[0]]
        rows.sort(key=lambda p: p.receipt)
        signs = torch.tensor([1. if p.label == 'change' else -1. for p in rows])
        if reverse:
            signs = -signs
        margins = torch.tensor([adapted_margin(head, p.feature) for p in rows])
        target = signs * margins.abs().median().clamp_min(1e-6)
        x = torch.stack([_context(head, p.feature) for p in rows])
        bank = encode_associations(x, (target - margins)[:, None], ridge=.1)
        packet[key] = {'keys': bank.keys, 'values': bank.values, 'sources': [p.receipt for p in rows],
                       'vote': 'change' if signs.min() > 0 else 'alias' if signs.max() < 0 else None}
    return packet


def local_read(packet, heads, field, before, after, feature):
    head = heads[field]
    base = adapted_margin(head, feature)
    numeric = coordinate_signal(field, before, after)
    decision = numeric or ('change' if base > 0 else 'alias' if base < 0 else 'uncertain')
    group = packet.get(edit_key(field, before, after))
    if not group:
        return dict(decision=decision, margin=base, vote=decision, sources=[])
    bank = LowRankFastWeight(group['keys'], group['values'])
    score = base + float(bank.read(_context(head, feature)).squeeze(-1))
    return dict(decision='change' if score > 0 else 'alias' if score < 0 else 'uncertain',
                margin=score, vote=group['vote'] or decision, sources=group['sources'])
