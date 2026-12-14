"""Project a reviewed term onto the present text, never onto a memorized owner."""
from dataclasses import dataclass

from .research_role_spans import spans


@dataclass(frozen=True)
class Match:
    index: int
    start: int
    stop: int
    version: str
    review: str | None


@dataclass(frozen=True)
class Resolution:
    entity: str
    value: str
    version: str
    review: str | None


def resolve(trace, scope, query):
    """Resolve one current value or one explicitly reviewed alias within a relation."""
    if not query.strip():
        return None
    found = []
    for entity, relation in trace.history:
        if relation != scope:
            continue
        current = trace.current(entity, relation)
        if current is None:
            continue
        review = trace.evidence(entity, relation, query)
        if current.value == query or review is not None:
            found.append(Resolution(entity, current.value, current.event, review))
    return found[0] if len(found) == 1 else None


def locate(trace, scope, text, query):
    """One active term and a single supporting clause are both required."""
    if not query.strip():
        return None
    resolution = resolve(trace, scope, query)
    if resolution is None:
        return None
    matches = [Match(i, a, b, resolution.version, resolution.review)
               for i, (a, b, s) in enumerate(spans(text)) if resolution.value in s]
    return matches[0] if len(matches) == 1 else None
