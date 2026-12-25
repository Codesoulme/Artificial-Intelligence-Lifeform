"""T1180. Soft weighting and prequential evaluation on identical received evidence."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "recall_1179"
sys.path.insert(0, str(PRIOR))
# run1177 sets the four thread limits before NumPy is initialized.
import run1179 as prior
import numpy as np
from journey import Person, Backbone, public_seed, world, record, encode

old = prior.old
FIT = prior.FIT
METHODS = (
    "blend",
    "hard",
    "recent",
    "equal",
    "graph",
    "continuous",
    "frozen",
    "legacy",
    "frequency",
    "random",
    "given",
)
CHECK = ("hard", "graph", "equal", "recent", "frequency")


def guard():
    prior.guard()
    if (HERE / "STOP").exists():
        raise RuntimeError("STOP")


def prices(a, b, alpha, w):
    k = alpha[:, None]
    return ((255 - k) * old.costs(a, w) + k * old.costs(b, w) + 127) // 255


def observe(q, v):
    visible = np.full((len(q), 6), -1, int)
    visible[np.arange(len(q))[:, None], q] = v
    x, y = visible[:, old.LEFT], visible[:, old.RIGHT]
    return np.where((x >= 0) & (y >= 0), x == y, -1)


def updated(a, b, alpha, w, obs):
    def likelihood(h):
        p = old.costs(h, w)
        # Exactly three factors of at most one million.
        return np.where(obs < 0, 1, np.where(obs == 1, p, 1000000 - p)).prod(1, dtype=np.int64)

    assert ((obs >= 0).sum(1) == 3).all() and ((0 < alpha) & (alpha < 255)).all()
    odds = np.log(alpha / (255 - alpha)) + 0.35 * np.log(likelihood(b) / likelihood(a))
    return np.rint(255 / (1 + np.exp(-odds.clip(-6, 6)))).astype(int)


def advance(a, b, alpha, w, q, v):
    obs = observe(q, v)
    return old.tick(b, obs, w), updated(a, b, alpha, w, obs)


def simulate(ws, fit, m):
    w = fit["graph"]["weights"]
    if m in ("hard", "recent", "equal"):
        return prior.simulate(ws, w, "gate" if m == "hard" else m)
    if m != "blend":
        return old.simulate(ws, fit, m)
    labels = np.array([s["reports"] for s in ws])
    order = np.array([s["order"] for s in ws])
    a = prior.calibrated(labels[:, :4], w)
    b = np.full_like(a, 1 / 15)
    alpha = np.full(len(ws), 128, int)
    q = np.empty((len(ws), 36, 3), int)
    v = np.empty_like(q)
    history = [prior.codes(a, b, alpha)]
    for t in range(36):
        q[:, t] = old.choose(prices(a, b, alpha, w), order[:, t])
        v[:, t] = np.take_along_axis(labels[:, t + 4], q[:, t], 1)
        b, alpha = advance(a, b, alpha, w, q[:, t], v[:, t])
        history.append(prior.codes(a, b, alpha))
    return q, v, np.stack(history, 1)


def predictions(cal, q, v, fit):
    """No future or unrequested reports are passed into the per-step calculation."""
    w = fit["graph"]["weights"]
    a = prior.calibrated(cal, w)
    b = np.full_like(a, 1 / 15)
    alpha = np.full(len(q), 128, int)
    margin = np.zeros(len(q), int)
    graph = a.copy()
    cont = b.copy()
    legacy = np.ones(a.shape, int)
    rule, rates = (np.array(fit["legacy"][k]) for k in ("rule", "rates"))
    counts = np.ones_like(legacy)
    seen = counts * 2

    def learn(obs):
        nonlocal cont, legacy
        cont = old.tick(cont, obs, w, quantize=False)
        legacy = np.where(obs >= 0, rule[legacy + 4 * obs], legacy)
        counts[:] += obs == 1
        seen[:] += obs >= 0

    for row in cal.transpose(1, 0, 2):
        learn((row[:, old.LEFT] == row[:, old.RIGHT]).astype(int))
    for t in range(36):
        x, y = old.costs(a, w), old.costs(b, w)
        yield dict(
            blend=prices(a, b, alpha, w) / 1e6,
            hard=np.where(margin[:, None] > 0, y, x) / 1e6,
            recent=y / 1e6,
            equal=(x + y) / 2e6,
            graph=old.costs(graph, w) / 1e6,
            continuous=old.costs(cont, w) / 1e6,
            frozen=x / 1e6,
            legacy=rates[legacy],
            frequency=counts / seen,
        )
        obs = observe(q[:, t], v[:, t])
        learn(obs)
        graph = old.tick(graph, obs, w)
        alpha = updated(a, b, alpha, w, obs)
        b, margin = prior.advance(a, b, margin, w, q[:, t], v[:, t])


def fixed_probe(ws, q, v, fit):
    cal = np.array([s["reports"][:4] for s in ws])
    loss = np.empty((len(ws), 36, len(METHODS) - 2))
    for t, pred in enumerate(predictions(cal, q, v, fit)):
        replies = np.array([s["reports"][t + 4] for s in ws])
        same = replies[:, old.LEFT] == replies[:, old.RIGHT]
        assert tuple(pred) == METHODS[:-2]
        for j, p in enumerate(pred.values()):
            assert ((p > 0) & (p < 1)).all()
            loss[:, t, j] = -np.log(np.where(same, p, 1 - p)).mean(1)
    return loss


def pack(a, b, alpha):
    z = int(alpha[0])
    return old.packed(a) + old.packed(b) + [z // 64, z // 16 % 4, z // 4 % 4, z % 4, 2]


def unpack(d):
    return old.unpacked(d), old.unpacked(d[30:]), np.array([64 * d[60] + 16 * d[61] + 4 * d[62] + d[63]])


def live(s, w, arm, base):
    src = world(s["seed"])
    keys = src["keys"]
    loc = [k for k in range(96) if k not in keys][:65]
    person = Person(arm, s["seed"], base)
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
    a = prior.calibrated(np.array([s["reports"][:4]]), w)
    write(loc, pack(a, np.full_like(a, 1 / 15), [128]))
    mark("calibration")
    for t, (addr, claim) in enumerate(s["messages"]):
        guard()
        digits = person.directions(loc).tolist()
        a, b, m = unpack(digits)
        q = old.choose(prices(a, b, m, w), np.array([s["order"][t]]))[0].tolist()
        answers = [s["reports"][t + 4][q[0]]]
        if t == 18:
            write(loc[-1:], answers)
            mark("pending", query=q, proposal=[addr, claim])
            digits[-1] = answers[0] = int(person.directions(loc[-1:])[0])
        answers.extend(s["reports"][t + 4][j] for j in q[1:])
        b, m = advance(a, b, m, w, np.array([q]), np.array([answers]))
        new = pack(a, b, m)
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


def summarize(rows, probe, n):
    draws = np.random.default_rng(1180).integers(n, size=(5000, n))
    totals = {k: v.sum(0).tolist() for k, v in rows.items()}
    tests = {
        arm + "/" + m: compare(rows[arm + "/blend"][:, 2] - rows[arm + "/" + m][:, 2], draws)
        for arm in old.ARMS
        for m in METHODS[1:]
    }
    gates = {m: tests["switch/" + m]["ci"][1] < 0 for m in CHECK}
    a, b = totals["switch/blend"], totals["switch/graph"]
    gates.update(wrong=a[0] <= b[0], miss=a[1] <= b[1])
    for arm in ("stable", "return"):
        gates[arm] = totals[arm + "/blend"][2] <= totals[arm + "/graph"][2]
    probe["pooled"] = np.mean([probe[k] for k in old.ARMS], axis=0)
    scores = {}
    for arm, values in probe.items():
        for j, m in enumerate(METHODS[:-2]):
            diff = values[:, 0] - values[:, j]
            scores[arm + "/" + m] = dict(
                loss=float(values[:, j].mean()),
                delta=float(diff.mean()),
                ci=np.percentile(diff[draws].mean(1), [2.5, 97.5]).tolist(),
            )
    gates["fixed"] = scores["pooled/hard"]["delta"] < 0
    return dict(
        totals=totals,
        tests=tests,
        gates=gates,
        probe=scores,
        probe_columns=METHODS[:-2],
        passed=all(gates.values()) if n > 1 else None,
    )


def main(dest, pilot):
    guard()
    dest.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    fit = json.loads(FIT.read_bytes())["fit"]
    w = fit["graph"]["weights"]
    seeds = [236999] if pilot else list(range(237000, 237128))
    rows, times, probe = {}, {}, {}
    with (
        (dest / "events.jsonl.gz").open("xb") as file,
        gzip.GzipFile(filename="", fileobj=file, mode="wb", mtime=0) as f,
    ):
        for arm in old.ARMS:
            ws = [old.scene(seed, arm) for seed in seeds]
            data = [{} for _ in seeds]
            for m in METHODS:
                guard()
                clock = time.perf_counter()
                q, v, z = simulate(ws, fit, m)
                times[arm + "/" + m] = time.perf_counter() - clock
                score = old.score(ws, q, v)
                rows[arm + "/" + m] = score
                for i, event in enumerate(data):
                    event[m] = [q[i].tolist(), v[i].tolist(), score[i].tolist()]
                    if m in ("blend", "hard", "graph"):
                        event[m].append(z[i].tolist())
                if m == "graph":
                    loss = fixed_probe(ws, q, v, fit)
                    probe[arm] = loss.mean(1)
                    offset = np.array([s["cut"] for s in ws]) + (10 if arm == "return" else 0)
                    steps = np.arange(10 if arm == "return" else 18)
                    probe[arm + "_window"] = loss[
                        np.arange(len(ws))[:, None], offset[:, None] + steps
                    ].mean(1)
            for s, event, per_step in zip(ws, data, loss):
                f.write(encode([s, event, per_step.tolist()]) + b"\n")
            if arm == "return":
                print("building first individual", flush=True)
                base = Backbone(public_seed(seeds[0]))
                demo = {
                    a: live(ws[0], w, a, base if a == "core" else None) for a in ("core", "gate_table")
                }
                old.prev.save(dest / "core.json", demo)
    report = summarize(rows, probe, len(seeds))
    paths = [HERE / p for p in ("PLAN.md", "run1180.py", "audit.py")] + [
        PRIOR / "run1179.py",
        PRIOR / "audit.py",
        prior.PRIOR / "run1178.py",
        prior.PRIOR / "audit.py",
        FIT,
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
        columns=old.COLUMNS,
        seconds=time.perf_counter() - start,
        simulation_wall_seconds=times,
        python=sys.version.split()[0],
        numpy=np.__version__,
        shared=base.size + base.index_size,
        sources={
            p.relative_to(old.ROOT)
            .as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n"))
            .hexdigest()
            for p in paths
        },
    )
    old.prev.save(dest / "report.json", report)
    print("worlds", len(seeds), "checks", report["gates"])


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    cli = argparse.ArgumentParser()
    cli.add_argument("dest", type=Path)
    cli.add_argument("--pilot", action="store_true")
    args = cli.parse_args()
    main(args.dest, args.pilot)
