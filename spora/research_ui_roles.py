"""Research-only UI action transfer with labels bound to the last observed outcome."""

import re

import torch

from .research_ui_scope import ScopeReadout


ROLES = ('甲项', '乙项')
VIEWS = ('literal', 'roles')


def prompts(labels, previous, question):
    if (len(labels) != 2 or not all(isinstance(s, str) and s.strip() for s in labels)
            or labels[0] in labels[1] or labels[1] in labels[0]
            or type(previous) is not int or previous not in (0, 1)
            or not isinstance(question, str) or not question.strip()
            or any(role in question for role in ROLES)):
        raise ValueError('Invalid binary role binding')
    ordered = (labels[previous], labels[1 - previous])
    mapping = dict(zip(ordered, ROLES, strict=True))
    # Only bind exact catalog mentions. No polarity or intent rules here.
    pattern = '|'.join(map(re.escape, ordered))
    masked = re.sub(pattern, lambda m: mapping[m[0]], question)

    def render(names, text):
        return f'上次：{names[0]}。另一项：{names[1]}。\n请求：{text}'

    return render(ordered, question), render(ROLES, masked)


def fit(model, store, vectors):
    """Fit only from active, independently confirmed pairs, never from evaluation labels."""
    model.refresh(store, vectors)
    keys = [{e.question: e.target for e in model.examples.get(effect, ())} for effect in model.effects]
    questions = sorted(keys[0].keys() & keys[1].keys())
    if not questions:
        return {}
    x, y = [], []
    for q in questions:
        views = vectors[q].reshape(2, len(VIEWS), -1)
        for p, effect in enumerate(model.effects):
            x.append(views[p])
            y.append(1 if keys[p][q] == effect else -1)
    if len(set(y)) < 2:
        return {}
    features = torch.stack(x)
    return {name: ScopeReadout.fit(features[:, i], y) for i, name in enumerate(VIEWS)}
