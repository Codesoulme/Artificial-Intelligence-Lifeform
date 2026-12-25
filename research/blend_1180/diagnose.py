"""Post-hoc one-step decisions on a common history. No counterfactual feeds back."""

import gzip
import hashlib
import itertools
import json
from pathlib import Path
import sys
import run1180 as run
import numpy as np


def majority_error(groups):
    # Enumerate the independent shared faults followed by three individual flips.
    result = 0.0
    rates = [0.2] * (max(groups) + 1) + [0.03] * 3
    for bits in itertools.product((0, 1), repeat=len(rates)):
        if sum(bits[g] ^ flip for g, flip in zip(groups, bits[-3:])) >= 2:
            result += float(np.prod([r if b else 1 - r for r, b in zip(rates, bits)]))
    return result


def diagnose(dest):
    fit = json.loads(run.FIT.read_bytes())["fit"]
    report = json.loads((dest / "report.json").read_bytes())
    assert len(report["seeds"]) == 128
    clean, dup = majority_error([0, 1, 2]), majority_error([0, 0, 1])
    assert abs(clean - (3 * 0.218**2 - 2 * 0.218**3)) < 1e-12 and dup > clean
    assert abs(dup - majority_error([1, 0, 1])) < 1e-12
    rows, summary = {}, {}
    draws = np.random.default_rng(11801).integers(128, size=(5000, 128))
    methods = run.METHODS[:-2]
    with gzip.open(dest / "events.jsonl.gz", "rt") as f:
        for arm in run.old.ARMS:
            run.guard()
            scenes, events, _ = zip(*(json.loads(next(f)) for _ in range(128)))
            assert all(s["arm"] == arm and s["seed"] == seed for s, seed in zip(scenes, report["seeds"]))
            cal = np.array([s["reports"][:4] for s in scenes])
            q, v = [np.array([e["graph"][i] for e in events]) for i in (0, 1)]
            groups = np.array([s["groups"][4:] for s in scenes])
            order = np.array([s["order"] for s in scenes])
            choices = {m: [] for m in methods}
            for t, forecast in enumerate(run.predictions(cal, q, v, fit)):
                for m, p in forecast.items():
                    cost = np.rint(p * (2e6 if m == "equal" else 1e6)).astype(int)
                    choices[m].append(run.old.choose(cost, order[:, t]))
            choices = {m: np.stack(z, 1) for m, z in choices.items()}
            assert np.array_equal(q, choices["graph"])
            offset = np.array([s["cut"] + (10 if arm == "return" else 0) for s in scenes])
            age = np.arange(36)[None, :] - offset[:, None]
            mask = (
                np.ones_like(age, bool)
                if arm == "stable"
                else (age >= 0) & (age < (18 if arm == "switch" else 10))
            )

            def collision(picks):
                g = np.take_along_axis(groups, picks, 2)
                return (np.diff(np.sort(g, axis=2), axis=2) == 0).any(2)

            for m, ch in choices.items():
                key = arm + "/" + m
                own = np.array([e[m][0] for e in events])
                common = collision(ch)
                changed = (np.sort(ch, axis=2) != np.sort(choices["blend"], axis=2)).any(2)
                harm = collision(choices["blend"]) & ~common
                rescue = ~collision(choices["blend"]) & common
                values = np.stack(
                    [(mask & x).sum(1) for x in (common, collision(own), changed, harm, rescue)], 1
                )
                assert values[:, 1].sum() == report["totals"][key][3]
                assert np.all(
                    values[:, 0] + values[:, 3] - values[:, 4]
                    == (mask & collision(choices["blend"])).sum(1)
                )
                rows[key] = values.tolist()
                gap = values[:, 3] - values[:, 4]
                summary[key] = dict(
                    totals=values.sum(0).tolist(),
                    ci=np.percentile(gap[draws].mean(1), [2.5, 97.5]).tolist(),
                    expected=float(mask.sum() * clean + (dup - clean) * values[:, 0].sum()),
                )
        assert not f.read()
    source = hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    result = dict(
        source=source,
        distinct=clean,
        duplicate=dup,
        rows=rows,
        summary=summary,
        columns=["fixed_duplicate", "own_duplicate", "set_changed", "new_duplicate", "avoided_duplicate"],
    )
    path = dest / "diagnosis.json"
    if path.exists():
        assert json.loads(path.read_bytes()) == result
    else:
        run.old.prev.save(path, result)
    print("common-history selections", clean, dup, summary["switch/equal"], summary["switch/graph"])


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    diagnose(Path(sys.argv[1]))
