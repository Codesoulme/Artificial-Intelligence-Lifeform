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


def locate(trace, scope, text, query):
    """One active term and a single supporting clause are both required."""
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
            found.append((current, review))
    if len(found) != 1:
        return None
    current, review = found[0]
    matches = [Match(i, a, b, current.event, review) for i, (a, b, s) in enumerate(spans(text))
               if current.value in s]
    return matches[0] if len(matches) == 1 else None
