"""Route attributed observations to a known person before interpreting the event."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .research_clause_actions import clauses, named_sources, substitute_names
from .research_version_timeline import effective_order


@dataclass(frozen=True)
class Attribution:
    start: int
    stop: int
    header: str
    body: str
    people: tuple[str, ...]
    masked: str


def split(text, roster):
    """Controlled transcript format: attribution and statement separated by a colon."""
    if not roster or len(set(roster)) != len(roster) or not all(n.strip() for n in roster):
        raise ValueError('Distinct enrolled names required')
    if any(a in b for a in roster for b in roster if a != b):
        raise ValueError('Overlapping roster names need an explicit span')
    parts = []
    for start, stop, raw in clauses(text):
        header, sep, body = raw.partition('：')
        if not sep or not header.strip() or not body.strip(' 。；'):
            raise ValueError('Expected one attributed statement per clause')
        names = named_sources(header, [(n, n) for n in roster])
        if any(n not in header for n in names):
            raise ValueError('Unverified name offsets')
        people = tuple(sorted(names, key=header.index))
        masked = substitute_names(header, dict(zip(people, '甲乙'))) if len(people) == 2 else ''
        parts.append(Attribution(start, stop, header, body, people, masked))
    return tuple(parts)


def fit_roles(matrix, owners):
    if (matrix.ndim != 2 or matrix.size(0) != len(owners) or set(owners) != {0, 1, 2}
            or not torch.isfinite(matrix).all() or (matrix.norm(dim=1) < 1e-6).any()):
        raise ValueError('Need first, second and unresolved attributions')
    x = F.normalize(matrix.float(), dim=1)
    target = F.one_hot(torch.tensor(owners), 3).float()
    return x.T @ torch.linalg.solve(x @ x.T + 0.1 * torch.eye(len(x)), target)


def owners(parts, mode, role):
    """Each clause is resolved independently. Do not infer a second owner by exclusion."""
    if mode not in ('single', 'first', 'last', 'learned'):
        raise ValueError('Unknown attribution mode')
    result = []
    for part in parts:
        if len(part.people) == 1:
            owner = part.people[0]
        elif len(part.people) != 2 or mode == 'single':
            owner = None
        else:
            pos = role(part.masked) if mode == 'learned' else int(mode == 'last')
            if pos not in (0, 1, 2):
                raise ValueError('Invalid owner decision')
            owner = part.people[pos] if pos < 2 else None
        result.append(owner)
    return tuple(result)


def choose(assigned, name):
    if not name:
        raise ValueError('A target is required')
    hits = [i for i, n in enumerate(assigned) if n == name]
    return hits[0] if len(hits) == 1 else None


def current_evidence(stream, roster, name, *, as_of, known_by, role):
    """One field per stream of Notes. Only revisions of the same document supersede each other."""
    if name not in roster:
        return None
    documents, days = {}, {}
    for pos, item in enumerate(stream):
        documents.setdefault(item.scope, []).append(pos)
    for positions in documents.values():
        stamps = [(stream[i].effective, stream[i].observed) for i in positions]
        for j in effective_order(stamps, as_of=as_of, known_by=known_by):
            pos = positions[j]
            item = stream[pos]
            if item.withdrawn is None or item.withdrawn > known_by:
                days.setdefault(item.effective, []).append(pos)
    for day in sorted(days, reverse=True):
        hits = []
        for pos in days[day]:
            parts = split(stream[pos].text, roster)
            assigned = owners(parts, 'learned', role)
            for part, owner in zip(parts, assigned, strict=True):
                if owner is None and name in part.people:
                    return None
                if owner == name:
                    hits.append((pos, part))
        if hits:
            return hits[0] if len(hits) == 1 else None
    return None
