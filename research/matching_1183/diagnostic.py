"""Post hoc, one-step ablation on never-queried-this-step pairs. Counterfactual choices do not update the history."""

import gzip, itertools, json, sys
from pathlib import Path
import run1183 as run
import numpy as np


def inspect_missing(dest):
    # Retrospective only. Can a readout distinguish untouched rows without the event ledger?
    trace = json.loads((dest / "core.json").read_bytes())["core"]
    counts = dict(taught=0, untouched=0, taught_zero=0, untouched_nonzero=0)
    for step in trace:
        state = step["state"]
        taught = {j for e in state["events"] if e.get("written") for j in e["keys"]}
        nonzero = {i for i, row in enumerate(state["places"]) if any(row)}
        counts["taught"] += len(taught)
        counts["untouched"] += 96 - len(taught)
        counts["taught_zero"] += len(taught - nonzero)
        counts["untouched_nonzero"] += len(nonzero - taught)
    return dict(
        **counts, snapshots=len(trace), before=trace[-2]["places"][8:], after=trace[-1]["places"][8:]
    )


def first_choice(items, lo, length, weights):
    # Same random history as the ranking test. Only the random receipts update beliefs.
    scenes = [s for s, _, _ in items]
    n = len(scenes)
    q, v = map(np.array, zip(*(e["random"][:2] for _, e, _ in items)))
    groups = np.array([s["groups"][4:] for s in scenes])
    answers = np.array([s["reports"][4:] for s in scenes])
    order = np.array([s["order"] for s in scenes])
    truth = np.array([s["truth"] for s in scenes])
    counts = run.counts(np.array([s["reports"][:4] for s in scenes]))
    out = {}
    for j, m in enumerate(("learn", "fixed")):
        w = weights[m]
        p = a = run.anchor(counts, w)
        dup = errors = 0
        for t in range(36):
            p = run.decode(run.quant(p))
            prices = run.prices(p)
            ask = run.old.choose(prices, order[:, t])
            g = np.take_along_axis(groups[:, t], ask, 1)
            active = (lo <= t) & (t < lo + length)
            dup += int(((np.diff(np.sort(g), axis=1) == 0).any(1) & active).sum())
            yes = np.take_along_axis(answers[:, t], ask, 1).sum(1) > 1
            errors += int(((yes != truth[:, t]) & active).sum())
            p = run.advance(p, a, w, q[:, t], v[:, t])
        out[m] = dict(duplicates=dup, errors=errors)
    return out


def analyze(dest):
    report = json.loads((dest / "report.json").read_bytes())
    w = report["weights"]["learn"]
    h, r = w[3:]
    # Every perfect matching has equal numbers of internal edges on both sides of a 3+3 split.
    for triple in itertools.combinations(range(6), 3):
        other = sorted(set(range(6)) - set(triple))

        def inside(nodes):
            return run.INC[:, [run.old.INDEX[a, b] for a, b in itertools.combinations(nodes, 2)]].sum(1)

        assert np.array_equal(inside(triple), inside(other))
    n = len(report["seeds"])
    draws = np.random.default_rng(11830).integers(n, size=(5000, n))
    out = {}
    with gzip.open(dest / "events.jsonl.gz", "rt") as stream:
        for arm in ("stable", "switch", "return"):
            run.guard()
            items = [json.loads(next(stream)) for _ in range(n)]
            scenes = [s for s, _, _ in items]
            assert [s["seed"] for s in scenes] == report["seeds"] and all(s["arm"] == arm for s in scenes)
            q, v, _, z = map(np.array, zip(*(e["learn"] for _, e, _ in items)))
            groups = np.array([s["groups"][4:] for s in scenes])
            a = run.anchor(run.counts(np.array([s["reports"][:4] for s in scenes])), w)
            lo = (
                np.zeros(n, int)
                if arm == "stable"
                else np.array([s["cut"] for s in scenes]) + 10 * (arm == "return")
            )
            length = {"stable": 36, "switch": 18, "return": 10}[arm]
            totals = np.zeros((n, 7))
            for t in range(36):
                before = run.decode(z[:, t])
                full = run.advance(before, a, w, q[:, t], v[:, t])
                assert np.array_equal(run.quant(full), z[:, t + 1])
                # Replace this step's likelihood with one. Keep the same learned drift and anchor.
                idle = (1 - h - r) * before + h / 15 + r * a
                actual = run.decode(z[:, t + 1]) @ run.INC
                blank = run.decode(run.quant(idle)) @ run.INC
                chosen = np.zeros((n, 6), bool)
                chosen[np.arange(n)[:, None], q[:, t]] = True
                left, right = run.old.LEFT, run.old.RIGHT
                mask = ~(chosen[:, left] | chosen[:, right])
                assert np.all(mask.sum(1) == 3)
                actual, blank, truth = [
                    x[mask].reshape(n, 3)
                    for x in (actual, blank, groups[:, t, left] == groups[:, t, right])
                ]
                delta = np.abs(actual - blank)
                x = (actual - truth) ** 2
                y = (blank - truth) ** 2
                rows = np.column_stack(
                    [
                        x.sum(1),
                        y.sum(1),
                        delta.sum(1),
                        (delta > 1e-12).sum(1),
                        (x < y - 1e-12).sum(1),
                        (x > y + 1e-12).sum(1),
                        np.ones(n) * 3,
                    ]
                )
                totals += rows * ((t >= lo) & (t < lo + length))[:, None]
            x, y, d, changed, better, worse, num = totals.sum(0)
            assert int(num) == 3 * n * length
            diff = (totals[:, 0] - totals[:, 1]) / (3 * length)
            out[arm] = dict(
                first_choice=first_choice(items, lo, length, report["weights"]),
                pairs=int(num),
                changed=int(changed),
                improved=int(better),
                worsened=int(worse),
                mean_abs_shift=d / num,
                full=x / num,
                blank=y / num,
                diff=diff.mean(),
                ci=np.quantile(diff[draws].mean(1), [0.025, 0.975]).tolist(),
                by_world=diff.tolist(),
            )
            print(arm, {k: v for k, v in out[arm].items() if k != "by_world"})
        assert not stream.read()
    out["unwritten"] = inspect_missing(dest)
    return out


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    folder = Path(sys.argv[1])
    result = analyze(folder)
    file = folder / "diagnostic.json"
    if file.exists():
        assert json.loads(file.read_bytes()) == result
    else:
        run.save(file, result)
