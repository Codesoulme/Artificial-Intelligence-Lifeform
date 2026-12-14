"""Read-only attribution to original spans in a scoped, dated record."""
import torch
from torch.nn import functional as F

from .research_clause_actions import named_sources, substitute_names
from .research_clause_intent import clause_ends
from .research_version_timeline import effective_order


FIRST, SECOND, EMPTY, BOTH = range(4)


def current(notes, scope, *, as_of, known_by):
    """A withdrawn latest snapshot does not silently restore an older assignment."""
    candidates = [(i, n) for i, n in enumerate(notes) if n.scope == scope]
    order = effective_order([(n.effective, n.observed) for _, n in candidates],
                            as_of=as_of, known_by=known_by)
    if not order:
        return None
    i, note = candidates[order[-1]]
    if note.withdrawn is not None and note.withdrawn <= known_by:
        return None
    return i, note.text


def spans(text):
    left = 0
    for end in clause_ends(text):
        raw = text[left:end+1]
        fragment = raw.strip(' ，,。；;！？.!?\n\t')
        if fragment:
            start = left + raw.index(fragment)
            yield start, start+len(fragment), fragment
        left = end+1


def windows(text):
    return tuple(text[i:i+2] for i in range(max(len(text)-1, 1)))


def mask(text, names):
    if len(names) != 2 or not all(names) or names[0] in names[1] or names[1] in names[0]:
        raise ValueError('Two non-overlapping ordered names required')
    return substitute_names(text, dict(zip(names, '甲乙', strict=True)))


def explicit(text, names):
    found = named_sources(text, list(enumerate(names)))
    if not found:
        return EMPTY
    return BOTH if len(found) > 1 else next(iter(found))


def fit(samples, vectors):
    x = torch.stack([vectors[t] for t, _ in samples]).double()
    y = torch.tensor([label for _, label in samples])
    if set(y.tolist()) != set(range(4)) or not torch.isfinite(x).all():
        raise ValueError('Missing role or invalid features')
    center = x.mean(0)
    x = F.normalize(x-center, dim=1)
    weight = x.T @ torch.linalg.solve(x @ x.T + .1*torch.eye(len(x), dtype=x.dtype),
                                      F.one_hot(y, 4).double())
    return center, weight


def role_scores(text, names, vectors, head):
    center, weight = head
    return F.normalize(vectors[mask(text, names)].double()-center, dim=0) @ weight


def unique(scores):
    if not scores or not all(torch.isfinite(torch.tensor(scores))):
        raise ValueError('Missing or nonfinite retrieval scores')
    winners = [i for i, score in enumerate(scores) if score == max(scores)]
    return winners[0] if len(winners) == 1 else None


def inspect(text, query, names, vectors, head):
    """No gold span, relation or target enters retrieval. Keep evidence for local replay."""
    if not query.strip():
        raise ValueError('Empty lookup')
    pieces = list(spans(text))
    if not pieces:
        raise ValueError('Missing evidence')
    q = torch.stack([vectors[w] for w in windows(query)]).double()
    details = []
    for start, stop, fragment in pieces:
        h = torch.stack([vectors[w] for w in windows(fragment)]).double()
        interaction = q @ h.T
        values, indices = interaction.max(1)
        details.append(dict(start=start, stop=stop, literal=int(query in fragment),
                            pooled=float(vectors[query].double() @ vectors[fragment].double()),
                            local=float(values.mean()), matches=indices.tolist(), maxima=values.tolist(),
                            roles=role_scores(fragment, names, vectors, head).tolist(),
                            explicit=explicit(fragment, names)))
    picks = {k: unique([row[k] for row in details]) for k in ('literal', 'pooled', 'local')}
    if not any(row['literal'] for row in details):
        picks['literal'] = None
    return dict(spans=details, picks=picks)
