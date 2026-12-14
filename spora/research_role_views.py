"""Synthetic, source-bound multi-view adaptation of the local role reader."""
import torch

from .research_owner_learning import LocalRoles


def fit_views(base, anchors, families, support, mode):
    """One active grant per family; derived views never create new authorizations."""
    if mode not in ('single', 'pooled', 'expanded'):
        raise ValueError('Unknown view policy')
    features, teaching = {}, {}
    # An identical set of valid grants must lead to the same solve after any arrival order.
    for source in sorted(support):
        label, proofs = support[source]
        if type(label) is not int or label not in range(3) or not proofs or source not in families:
            raise ValueError('Expected a supported synthetic example')
        views = families[source]
        if (len(views) != 4 or next(iter(views)) != source or features.keys() & views.keys()
                or any(text in families for text in list(views)[1:])):
            raise ValueError('Ambiguous view family')
        if mode == 'expanded':
            selected = views
        elif mode == 'single':
            selected = {source: views[source]}
        else:
            center = torch.stack(list(views.values())).mean(0)
            selected = {source: torch.nn.functional.normalize(center, dim=0)}
        features.update(selected)
        teaching.update(dict.fromkeys(selected, (label, proofs)))
    reader = LocalRoles(base, anchors, features, teaching)
    if reader.bank is not None and reader.bank.read(anchors).abs().max().item() > 1e-4:
        raise ValueError('Anchor drift')
    return reader
