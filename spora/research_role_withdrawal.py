"""Read-only deletion forecasts for frozen, independently removable single-winner units."""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Candidate:
    frame: str
    similarity: float
    prediction: int


@dataclass(frozen=True)
class Forecast:
    current: int
    winner: str | None
    after_winner: int
    reachable: frozenset[int]
    minimum: int | None
    eligible: int
    tied: bool
    near: bool


def forecast(parent, threshold, active):
    """Reachable means after at least one removal; minimum is for a changed answer."""
    if parent not in (0, 1, 2) or not isfinite(threshold):
        raise ValueError('Invalid baseline')
    active = tuple(active)
    if len({r.frame for r in active}) != len(active) or any(
            not isfinite(r.similarity) or r.prediction not in (0, 1, 2) for r in active):
        raise ValueError('Expected unique finite unit observations')
    ranked = sorted((r for r in active if r.similarity > threshold), key=lambda r: (-r.similarity, r.frame))
    answers = [r.prediction for r in ranked] + [parent]
    # Each eligible unit can stand alone, unless it is already the sole active unit.
    possible = answers if len(active) > 1 else [parent] if active else []
    minimum = next((i for i, y in enumerate(answers) if y != answers[0]), None)
    return Forecast(answers[0], ranked[0].frame if ranked else None,
                    answers[1] if ranked else parent, frozenset(possible), minimum, len(ranked),
                    len(ranked) > 1 and ranked[0].similarity == ranked[1].similarity,
                    any(abs(r.similarity-threshold) <= 2e-6 for r in active))


def observe(model, x):
    """Project the current snapshot only. Do not reuse observations after a refresh."""
    snapshot = model.units
    reference = model.read(x)
    scores = x @ model.base
    threshold = float((model.anchors @ x).max() + 1e-6)
    rows = []
    if snapshot:
        similarities = model.keys @ x
        for (frame, (_, bank)), sim in zip(snapshot.items(), similarities.tolist(), strict=True):
            prediction = int((scores + bank.read(x)).argmax()) if sim > threshold else int(scores.argmax())
            rows.append(Candidate(frame, sim, prediction))
    parent = int(scores.argmax())
    view = forecast(parent, threshold, rows)
    if (snapshot is not model.units or view.current != reference['single'] or view.winner != reference['selected']):
        raise ValueError('Snapshot or current selection changed')
    return parent, threshold, tuple(rows)
