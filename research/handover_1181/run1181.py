"""T1181. Cross collector and chooser, then telescope adjacent handovers."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "blend_1180"
sys.path.insert(0, str(PRIOR))
import run1180 as base
import numpy as np
from journey import Backbone, public_seed, encode

old = base.old
save = old.prev.save
DECIDERS = ("blend", "graph", "equal", "recent", "frequency")
COLLECTORS = DECIDERS + ("random",)
METHODS = COLLECTORS + ("given",)
METRICS = ("same", "error")
TERMS = (
    "before",
    "now",
    "later",
    "total",
    "early_now",
    "early_later",
    "middle_now",
    "middle_later",
    "late_now",
    "late_later",
)


def guard():
    base.guard()
    if (HERE / "STOP").exists():
        raise RuntimeError("STOP")


def compact(q):
    return q @ np.array([36, 6, 1])


def window(ws):
    arm = ws[0]["arm"]
    start = np.array([s["cut"] for s in ws]) + (10 if arm == "return" else 0)
    age = np.arange(36) - start[:, None]
    if arm == "stable":
        return np.ones_like(age, bool)
    return (age >= 0) & (age < (18 if arm == "switch" else 10))


def outcomes(ws, picks):
    # Offline scoring only. The first two dimensions are world and path.
    ix = np.arange(len(ws))[:, None, None, None]
    t = np.arange(36)[None, None, :, None]
    g = np.array([s["groups"][4:] for s in ws])[ix, t, picks]
    v = np.array([s["reports"][4:] for s in ws])[ix, t, picks]
    duplicate = (np.diff(np.sort(g, axis=-1), axis=-1) == 0).any(-1)
    error = (v.sum(-1) > 1) != np.array([s["truth"] for s in ws])[:, None, :]
    return np.stack([duplicate, error], axis=-1).astype(int)


def cross(cal, orders, q, v, fit):
    picks = np.empty((len(q), len(DECIDERS), 36, 3), int)
    for t, forecasts in enumerate(base.predictions(cal, q, v, fit)):
        for i, m in enumerate(DECIDERS):
            p = np.rint(forecasts[m] * (2e6 if m == "equal" else 1e6)).astype(int)
            picks[:, i, t] = old.choose(p, orders[:, t])
    return picks


def handovers(cal, orders, replies, w, prefix):
    # Row (world, k) follows the prefix for k rounds. Both recurrent states
    # consume just the three reports returned to this particular path.
    n = len(cal)
    world = np.repeat(np.arange(n), 37)
    k = np.tile(np.arange(37), n)
    a = base.prior.calibrated(cal, w)[world]
    graph = a.copy()
    recent = np.full_like(a, 1 / 15)
    alpha = np.full(len(world), 128, int)
    path = np.empty((len(world), 36, 3), int)
    for t in range(36):
        guard()
        graph_turn = (k > t) if prefix == "graph" else (k <= t)
        cost = np.where(graph_turn[:, None], old.costs(graph, w), base.prices(a, recent, alpha, w))
        q = old.choose(cost, orders[world, t])
        v = replies[world[:, None], t, q]
        path[:, t] = q
        graph = old.tick(graph, base.observe(q, v), w)
        recent, alpha = base.advance(a, recent, alpha, w, q, v)
    return path.reshape(n, 37, 36, 3)


def decompose(ws, paths, prefix, immediate):
    signs = 1 if prefix == "graph" else -1
    delta = -signs * np.diff(outcomes(ws, paths), axis=1)
    start = np.array([s["cut"] for s in ws])
    age = np.arange(36) - start[:, None]
    t = np.arange(36)
    assert not delta[:, t[:, None] > t[None, :]].any()
    current = delta[:, t, t]
    assert np.array_equal(current, immediate)
    effect = (delta * window(ws)[:, None, :, None]).sum(2)

    def subtotal(x, mask):
        return (x * mask[:, :, None]).sum(1)

    parts = [
        subtotal(effect, age < 0),
        subtotal(current, window(ws)),
        subtotal(effect - current, window(ws)),
        effect.sum(1),
    ]
    for j in (0, 6, 12):
        mask = (age >= j) & (age < j + 6)
        parts.extend([subtotal(current, mask), subtotal(effect - current, mask)])
    assert np.array_equal(sum(parts[:3]), parts[3])
    return np.stack(parts, 1)


def evaluate(ws, fit, rows):
    arm = ws[0]["arm"]
    n = len(ws)
    cal = np.array([s["reports"][:4] for s in ws])
    order = np.array([s["order"] for s in ws])
    logs = [dict(actual={}, cross={}, paths={}) for _ in ws]
    immediate = {}
    for m in METHODS:
        guard()
        q, v, z = base.simulate(ws, fit, m)
        scores = old.score(ws, q, v)
        rows[arm + "/actual/" + m] = scores
        for i, log in enumerate(logs):
            log["actual"][m] = [q[i].tolist(), v[i].tolist(), scores[i].tolist()]
            if m in ("graph", "blend"):
                log["actual"][m].append(z[i].tolist())
        if m not in COLLECTORS:
            continue
        picks = cross(cal, order, q, v, fit)
        if m in DECIDERS:
            assert np.array_equal(picks[:, DECIDERS.index(m)], q)
        results = outcomes(ws, picks)
        immediate[m] = results[:, 0] - results[:, 1]
        values = (results * window(ws)[:, None, :, None]).sum(2)
        for j, name in enumerate(DECIDERS):
            rows[arm + "/cross/" + m + "/" + name] = values[:, j]
        for i, codes in enumerate(compact(picks)):
            logs[i]["cross"][m] = codes.tolist()
    if arm == "switch":
        replies = np.array([s["reports"][4:] for s in ws])
        for prefix in ("graph", "blend"):
            paths = handovers(cal, order, replies, fit["graph"]["weights"], prefix)
            parts = decompose(ws, paths, prefix, immediate[prefix])
            for j, term in enumerate(TERMS):
                rows["switch/path/" + prefix + "/" + term] = parts[:, j]
            for i, codes in enumerate(compact(paths)):
                logs[i]["paths"][prefix] = codes.tolist()
    return logs


def summarize(rows, n):
    draws = np.random.default_rng(1181).integers(n, size=(5000, n))
    totals = {k: x.sum(0).tolist() for k, x in rows.items()}
    effects = {}

    def add(key, x):
        effects[key] = base.compare(x, draws)

    for arm in old.ARMS:
        for m in METHODS[1:]:
            for label, col in zip(METRICS, (3, 2)):
                add(
                    f"{arm}/actual/{m}/{label}",
                    rows[arm + "/actual/blend"][:, col] - rows[arm + "/actual/" + m][:, col],
                )
        for m in COLLECTORS:
            k = arm + "/cross/" + m + "/"
            for col, label in enumerate(METRICS):
                add(k + label, rows[k + "blend"][:, col] - rows[k + "graph"][:, col])
    for prefix in ("graph", "blend"):
        for term in TERMS:
            k = "switch/path/" + prefix + "/" + term
            for col, label in enumerate(METRICS):
                add(k + "/" + label, rows[k][:, col])
    g = effects["switch/cross/graph/same"]
    replication = g["ci"][1] < 0 and effects["switch/actual/graph/same"]["diff"] >= 0
    transfer = all(effects["switch/cross/" + m + "/same"]["ci"][1] < 0 for m in COLLECTORS)
    gates = {
        m: effects["switch/actual/" + m + "/error"]["ci"][1] < 0 for m in ("graph", "equal", "frequency")
    }
    for label, col in [("false_accept", 0), ("miss", 1)]:
        gates[label] = totals["switch/actual/blend"][col] <= totals["switch/actual/graph"][col]
    for arm in ("stable", "return"):
        gates[arm] = effects[arm + "/actual/graph/error"]["diff"] <= 0
    return dict(
        totals=totals,
        effects=effects,
        replication=replication if n > 1 else None,
        transfer=transfer if n > 1 else None,
        gates=gates,
        eligible=all(gates.values()) if n > 1 else None,
    )


def main(dest, pilot):
    guard()
    dest.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    seeds = [238999] if pilot else list(range(239000, 239128))
    fit = json.loads(base.FIT.read_bytes())["fit"]
    w = fit["graph"]["weights"]
    rows = {}
    with (
        (dest / "events.jsonl.gz").open("xb") as raw,
        gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as f,
    ):
        for arm in old.ARMS:
            ws = [old.scene(seed, arm) for seed in seeds]
            logs = evaluate(ws, fit, rows)
            for s, log in zip(ws, logs):
                f.write(encode([s, log]) + b"\n")
            print("scored", arm, len(ws), flush=True)
            if arm == "return":
                backbone = Backbone(public_seed(seeds[0]))
                traces = {
                    m: base.live(ws[0], w, m, backbone if m == "core" else None)
                    for m in ("core", "gate_table")
                }
                save(dest / "core.json", traces)
    report = summarize(rows, len(seeds))
    paths = [HERE / p for p in ("PLAN.md", "run1181.py", "audit.py")] + [
        PRIOR / "run1180.py",
        PRIOR / "audit.py",
        base.PRIOR / "run1179.py",
        base.PRIOR / "audit.py",
        base.prior.PRIOR / "run1178.py",
        base.prior.PRIOR / "audit.py",
        base.FIT,
        old.PRIOR / "run1177.py",
    ]
    paths += [
        old.prev.CORE / p
        for p in (
            "person.py",
            "journey.py",
            "kernels.py",
            "spora189.py",
            "slow197.py",
            "fast190.py",
            "tape189.py",
        )
    ]
    report.update(
        seeds=seeds,
        weights=w,
        actual_columns=old.COLUMNS,
        metrics=METRICS,
        choosers=DECIDERS,
        python=sys.version.split()[0],
        numpy=np.__version__,
        shared=backbone.size + backbone.index_size,
        sources={
            p.relative_to(old.ROOT)
            .as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n"))
            .hexdigest()
            for p in paths
        },
        seconds=time.perf_counter() - start,
    )
    save(dest / "report.json", report)
    print(
        "replication, transfer, eligible", *[report[k] for k in ("replication", "transfer", "eligible")]
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    cli = argparse.ArgumentParser()
    cli.add_argument("dest", type=Path)
    cli.add_argument("--pilot", action="store_true")
    args = cli.parse_args()
    main(args.dest, args.pilot)
