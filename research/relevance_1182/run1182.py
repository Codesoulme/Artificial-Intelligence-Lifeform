"""T1182. Predict source agreement from two memories, trained on observed pairs only."""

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
from journey import Person, Backbone, public_seed, world, record, encode

old = base.old
save = old.prev.save
LEARNED = ("mixed", "uniform", "constant", "masked")
HOLD = ("blend", "equal", "frequency")
PROBES = LEARNED + ("blend", "graph", "equal", "recent")
METHODS = PROBES + ("frequency", "random", "given")
FEATURES = (
    "bias",
    "margin",
    "anchor",
    "recent",
    "distance",
    "anchor2",
    "recent2",
    "product",
    "mean_distance",
    "mean_anchor2",
    "mean_recent2",
)


def guard():
    base.guard()
    if (HERE / "STOP").exists():
        raise RuntimeError("STOP")


def features(a, b, k):
    def avg(x):
        return np.broadcast_to(x.mean(1, keepdims=True), x.shape)

    gap = np.abs(a - b)
    return np.stack(
        (
            np.ones_like(a),
            np.broadcast_to(2 * k[:, None] / 255 - 1, a.shape),
            a,
            b,
            gap,
            a * a,
            b * b,
            a * b,
            avg(gap),
            avg(a * a),
            avg(b * b),
        ),
        axis=-1,
    )


def training_log(fit):
    ws = [old.scene(240000 + i, old.ARMS[i % 3]) for i in range(387)]
    cal = np.array([s["reports"][:4] for s in ws])
    rq, rv, _ = base.simulate(ws, fit, "random")
    q, v = rq.copy(), rv.copy()
    for i, m in enumerate(("graph", "recent")):
        ix = np.flatnonzero(np.arange(len(ws)) // 3 % 3 == i)
        q[ix], v[ix], _ = base.simulate([ws[j] for j in ix], fit, m)
    return dict(cal=cal.tolist(), mixed=[q.tolist(), v.tolist()], uniform=[rq.tolist(), rv.tolist()])


def dataset(log, name, w):
    # Training receives no scene, unselected response, or switch label.
    q, v = map(np.array, log[name])
    a = base.prior.calibrated(np.array(log["cal"]), w)
    b = np.full_like(a, 1 / 15)
    k = np.full(len(q), 128, int)
    samples = []
    for t in range(36):
        x = features(a, b, k)
        p, r = old.costs(a, w) / 1e6, old.costs(b, w) / 1e6
        obs = base.observe(q[:, t], v[:, t])
        valid = obs >= 0
        assert np.all(valid.sum(1) == 3)
        samples.append(np.column_stack((x[valid], p[valid], r[valid], obs[valid])))
        b, k = base.advance(a, b, k, w, q[:, t], v[:, t])
    return np.vstack(samples)


def train(data, dim):
    x = np.ascontiguousarray(data[:, :dim])
    p, r, y = data[:, -3:].T

    def objective(theta):
        z = 1 / (1 + np.exp(-(x @ theta)))
        pred = p + z * (r - p)
        loss = -np.where(y == 1, np.log(pred), np.log1p(-pred)).mean()
        deriv = (pred - y) / (pred * (1 - pred)) * z * (1 - z) * (r - p)
        return float(loss), x.T @ deriv / len(x)

    theta = np.zeros(dim)
    direction = np.random.default_rng(1182).normal(size=dim)

    def check():
        loss, g = objective(theta)
        a, b = [objective(theta + eps * direction)[0] for eps in (1e-5, -1e-5)]
        err = abs((a - b) / 2e-5 - g @ direction)
        assert err < 1e-7
        return [loss, float(err)]

    start = check()
    m, v = np.zeros(dim), np.zeros(dim)
    for step in range(1, 121):
        if step % 10 == 0:
            guard()
        _, grad = objective(theta)
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad**2
        theta -= 0.05 * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)
    return dict(start=start, end=check(), weights=theta.tolist(), targets=len(x))


def params(models, mode):
    theta = np.array(models["mixed" if mode == "masked" else mode]["weights"])
    if mode == "masked":
        theta[1] = 0
    return theta


def forecast(a, b, k, w, theta):
    x = features(a, b, k)
    weight = 1 / (1 + np.exp(-(x[:, :, : len(theta)] @ theta)))
    p, r = old.costs(a, w), old.costs(b, w)
    cost = np.rint(p + (r - p) * weight).astype(int)
    return cost, weight


def simulate(ws, w, theta):
    reports = np.array([s["reports"] for s in ws])
    order = np.array([s["order"] for s in ws])
    a = base.prior.calibrated(reports[:, :4], w)
    b = np.full_like(a, 1 / 15)
    k = np.full(len(ws), 128, int)
    q = np.empty((len(ws), 36, 3), int)
    v = np.empty_like(q)
    history = [base.prior.codes(a, b, k)]
    for t in range(36):
        p, _ = forecast(a, b, k, w, theta)
        q[:, t] = old.choose(p, order[:, t])
        v[:, t] = np.take_along_axis(reports[:, t + 4], q[:, t], 1)
        b, k = base.advance(a, b, k, w, q[:, t], v[:, t])
        history.append(base.prior.codes(a, b, k))
    return q, v, np.stack(history, axis=1)


def probe(ws, q, v, w, models):
    labels = np.array([s["reports"] for s in ws])
    a = base.prior.calibrated(labels[:, :4], w)
    graph = a.copy()
    b = np.full_like(a, 1 / 15)
    k = np.full(len(ws), 128, int)
    loss = np.empty((len(ws), 36, len(PROBES)))
    means = np.empty((len(ws), 36))
    for t in range(36):
        predictions = []
        for m in LEARNED:
            p, weight = forecast(a, b, k, w, params(models, m))
            predictions.append(p / 1e6)
            if m == "mixed":
                means[:, t] = weight.mean(1)
        predictions.extend(
            [
                base.prices(a, b, k, w) / 1e6,
                old.costs(graph, w) / 1e6,
                (old.costs(a, w) + old.costs(b, w)) / 2e6,
                old.costs(b, w) / 1e6,
            ]
        )
        response = labels[:, t + 4]
        same = response[:, old.LEFT] == response[:, old.RIGHT]
        for j, p in enumerate(predictions):
            loss[:, t, j] = -np.log(np.where(same, p, 1 - p)).mean(1)
        graph = old.tick(graph, base.observe(q[:, t], v[:, t]), w)
        b, k = base.advance(a, b, k, w, q[:, t], v[:, t])
    return loss, means


def live(s, w, arm, backbone, theta):
    src = world(s["seed"])
    keys = src["keys"]
    loc = [k for k in range(96) if k not in keys][:65]
    person = Person(arm, s["seed"], backbone)
    trace = []

    def mark(name, **extra):
        trace.append(dict(record(person, src, name), **extra))

    def write(idx, val):
        if idx:
            person.lesson(idx, val)
            assert person.events[-1]["written"], (arm, len(trace), "write refused")

    mark("birth")
    person.teach_rules([x[:3] for x in src["train"]], [x[-1] for x in src["train"]])
    mark("rules")
    write(keys[:8], src["values"][:8])
    mark("lesson")
    a = base.prior.calibrated(np.array([s["reports"][:4]]), w)
    write(loc, base.pack(a, np.full_like(a, 1 / 15), [128]))
    mark("calibration")
    for t, (addr, claim) in enumerate(s["messages"]):
        guard()
        digits = person.directions(loc).tolist()
        a, b, m = base.unpack(digits)
        q = old.choose(forecast(a, b, m, w, theta)[0], np.array([s["order"][t]]))[0].tolist()
        answers = [s["reports"][t + 4][q[0]]]
        if t == 18:
            write(loc[-1:], answers)
            mark("pending", query=q, proposal=[addr, claim])
            digits[-1] = answers[0] = int(person.directions(loc[-1:])[0])
        answers.extend(s["reports"][t + 4][j] for j in q[1:])
        b, m = base.advance(a, b, m, w, np.array([q]), np.array([answers]))
        new = base.pack(a, b, m)
        edits = {k: v for k, v, u in zip(loc, new, digits) if v != u}
        write(list(edits), list(edits.values()))
        if sum(answers) > 1:
            write([keys[addr]], [claim])
        mark("message" + str(t), query=q, answers=answers)
    write(keys[8:], src["values"][8:])
    mark("continue")
    return trace


def compare(x, draws):
    ci = np.percentile(x[draws].mean(1), [2.5, 97.5]).tolist()
    return dict(diff=int(x.sum()), ci=ci, wins=int((x < 0).sum()), ties=int((x == 0).sum()))


def summarize(rows, loss, n):
    draws = np.random.default_rng(1182).integers(n, size=(5000, n))
    totals = {k: v.sum(0).tolist() for k, v in rows.items()}
    tests = {
        arm + "/" + m: compare(rows[arm + "/mixed"][:, 2] - rows[arm + "/" + m][:, 2], draws)
        for arm in old.ARMS
        for m in METHODS[1:]
    }
    for src in HOLD:
        loss[src] = np.mean([loss[arm + "/" + src] for arm in old.ARMS], axis=0)
    loss["all"] = np.mean([loss[src] for src in HOLD], axis=0)
    scores = {}
    for key, x in loss.items():
        for j, m in enumerate(PROBES):
            gap = x[:, 0] - x[:, j]
            scores[key + "/" + m] = dict(
                loss=float(x[:, j].mean()),
                diff=float(gap.mean()),
                ci=np.quantile(gap[draws].mean(1), [0.025, 0.975]).tolist(),
            )
    gates = {m: tests["switch/" + m]["ci"][1] < 0 for m in ("graph", "blend", "frequency")}
    a, b = totals["switch/mixed"], totals["switch/graph"]
    gates.update(false_accept=a[0] <= b[0], miss=a[1] <= b[1])
    for arm in ("stable", "return"):
        gates[arm] = tests[arm + "/graph"]["diff"] <= 0
    gates["transfer"] = all(
        scores[src + "/" + m]["ci"][1] < 0 for src in HOLD for m in ("blend", "constant")
    )
    gates["diversity"] = scores["all/uniform"]["ci"][1] < 0
    return dict(
        totals=totals,
        tests=tests,
        probe=scores,
        gates=gates,
        eligible=all(gates.values()) if n > 1 else None,
    )


def main(dest, pilot):
    guard()
    dest.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    fit = json.loads(base.FIT.read_bytes())["fit"]
    w = fit["graph"]["weights"]
    log = training_log(fit)
    (dest / "training.json.gz").write_bytes(gzip.compress(encode(log), mtime=0))
    batch = dataset(log, "mixed", w)
    models = dict(
        mixed=train(batch, 11), constant=train(batch, 1), uniform=train(dataset(log, "uniform", w), 11)
    )
    elapsed = time.perf_counter() - start
    del batch, log
    print("training", elapsed, models["mixed"]["end"], flush=True)
    seeds = [240999] if pilot else list(range(241000, 241128))
    rows, losses = {}, {}
    with (
        (dest / "events.jsonl.gz").open("xb") as raw,
        gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as f,
    ):
        for arm in old.ARMS:
            ws = [old.scene(seed, arm) for seed in seeds]
            data = [dict(actual={}, held={}) for _ in seeds]
            for m in METHODS:
                guard()
                q, v, z = (
                    simulate(ws, w, params(models, m)) if m in LEARNED else base.simulate(ws, fit, m)
                )
                scores = old.score(ws, q, v)
                rows[arm + "/" + m] = scores
                for i, event in enumerate(data):
                    event["actual"][m] = [q[i].tolist(), v[i].tolist(), scores[i].tolist()]
                    if m in ("graph", "mixed", "blend"):
                        event["actual"][m].append(z[i].tolist())
                if m in HOLD:
                    loss, means = probe(ws, q, v, w, models)
                    losses[arm + "/" + m] = loss.mean(1)
                    offset = np.array([s["cut"] for s in ws]) + (10 if arm == "return" else 0)
                    steps = np.arange(10 if arm == "return" else 18)
                    losses[arm + "_window/" + m] = loss[
                        np.arange(len(ws))[:, None], offset[:, None] + steps
                    ].mean(1)
                    for i, event in enumerate(data):
                        event["held"][m] = [loss[i].tolist(), means[i].tolist()]
            for s, event in zip(ws, data):
                f.write(encode([s, event]) + b"\n")
            print("scored", arm, len(ws), flush=True)
            if arm == "return":
                backbone = Backbone(public_seed(seeds[0]))
                traces = {
                    m: live(ws[0], w, m, backbone if m == "core" else None, params(models, "mixed"))
                    for m in ("core", "gate_table")
                }
                save(dest / "core.json", traces)
    report = summarize(rows, losses, len(seeds))
    paths = [HERE / p for p in ("PLAN.md", "run1182.py", "audit.py")] + [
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
        models=models,
        features=FEATURES,
        columns=old.COLUMNS,
        probe_columns=PROBES,
        python=sys.version.split()[0],
        numpy=np.__version__,
        shared=backbone.size + backbone.index_size,
        sources={
            p.relative_to(old.ROOT)
            .as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n"))
            .hexdigest()
            for p in paths
        },
        train_seconds=elapsed,
        seconds=time.perf_counter() - start,
    )
    save(dest / "report.json", report)
    print("checks", report["gates"])


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    cli = argparse.ArgumentParser()
    cli.add_argument("dest", type=Path)
    cli.add_argument("--pilot", action="store_true")
    args = cli.parse_args()
    main(args.dest, args.pilot)
