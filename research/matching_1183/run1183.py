"""T1183: learn dynamics and likelihoods over an explicit space of source matchings."""

import argparse, gzip, hashlib, itertools, json, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "relevance_1182"
sys.path.insert(0, str(PRIOR))
import run1182 as prev
import numpy as np
from journey import Backbone, Person, public_seed, world, record, encode

old, save = prev.old, prev.save
GROUPS = np.array(
    [p for p in itertools.combinations(range(15), 3) if len(set(sum((old.EDGES[j] for j in p), ()))) == 6]
)
INC = np.eye(15, dtype=int)[GROUPS].sum(1)
assert INC.shape == (15, 15) and (INC.sum(0) == 3).all()
TRIPLES = np.array([[old.INDEX[i, j] for i, j in itertools.combinations(t, 2)] for t in old.COMB])
MODES = ("learn", "fixed", "no_return", "static", "float")
METHODS = MODES + ("graph", "mixed", "recent", "frequency", "random", "given")
RANK = ("learn", "fixed", "graph", "frequency")
START = np.array([0.20, 0.70, 1.0, 0.04, 0.02])
RATE = np.array([0.02, 0.02, 0.05, 0.003, 0.003])
# For each outcome class, coefficients of 1, s and c.
DESIGN = np.array([[1, 3, 0], [1, -1, 0], [1, 2, 1], [1, -2, 1], [1, 0, -1]], float) / 4


def guard():
    prev.guard()
    if (HERE / "STOP").exists():
        raise RuntimeError("STOP")


def logbook():
    rows = []
    for i in range(384):
        s = old.scene(242000 + i, old.ARMS[i % 3])
        q = [o[:3] for o in s["order"]]
        v = [[s["reports"][t + 4][j] for j in req] for t, req in enumerate(q)]
        rows.append([s["reports"][:4], q, v])
    return rows


def counts(cal):
    return (cal[:, :, old.LEFT] == cal[:, :, old.RIGHT]).sum(1) @ INC.T


def outcomes(q, v):
    obs = prev.base.observe(q, v)
    shared = (obs >= 0).astype(int) @ INC.T
    agree = (obs == 1).astype(int) @ INC.T
    same = (v == v[:, :1]).all(1)[:, None]
    return np.where(shared == 0, np.where(same, 0, 1), np.where(same, 2, 4 - agree))


def norm(p):
    return p / p.sum(1, keepdims=True)


def anchor(n, w):
    return norm(np.exp((n - n.max(1, keepdims=True)) * w[2]))


def emission(w):
    return DESIGN @ np.array([1, w[0], w[1]])


def objective(n, codes, w):
    # Continuous training. Differentiate posterior normalization through the full episode.
    a = anchor(n, w)
    p = a
    h, r = w[3:]
    likelihood = emission(w)
    history = []
    loss = 0.0
    for code in codes:
        like = likelihood[code]
        joint = p * like
        z = joint.sum(1, keepdims=True)
        post = joint / z
        history.append((code, p, like, z, post))
        loss -= np.log(z).sum()
        p = (1 - h - r) * post + h / 15 + r * a
    g = np.zeros(5)
    carry = np.zeros_like(a)
    da = np.zeros_like(a)
    for code, p, like, z, post in reversed(history):
        g[3] += np.sum(carry * (1 / 15 - post))
        g[4] += np.sum(carry * (a - post))
        da += r * carry
        d = (1 - h - r) * carry
        dj = (d - (d * post).sum(1, keepdims=True) - 1) / z
        g[:2] += np.bincount(code.ravel(), weights=(dj * p).ravel(), minlength=5) @ DESIGN[:, 1:]
        carry = dj * like
    g[2] = np.sum((carry + da) * a * (n - (a * n).sum(1, keepdims=True)))
    size = len(n) * len(codes)
    return float(loss / size), g / size


def train(log):
    cal, q, v = map(np.array, zip(*log))
    n = counts(cal)
    codes = np.array([outcomes(q[:, t], v[:, t]) for t in range(36)])
    w = START.copy()
    m = np.zeros(5)
    u = m.copy()

    def check():
        loss, grad = objective(n, codes, w)
        errors = []
        for direction in np.eye(5):
            x, y = [objective(n, codes, w + eps * direction)[0] for eps in (1e-6, -1e-6)]
            errors.append(float(abs((x - y) / 2e-6 - grad @ direction)))
        assert max(errors) < 1e-7, errors
        return dict(loss=loss, gradient_errors=errors)

    start = check()
    for t in range(1, 101):
        if t % 5 == 0:
            guard()
        _, g = objective(n, codes, w)
        m = 0.9 * m + 0.1 * g
        u = 0.999 * u + 0.001 * g * g
        w -= RATE * (m / (1 - 0.9**t)) / (np.sqrt(u / (1 - 0.999**t)) + 1e-8)
        w = np.clip(w, [0.01, 0.60, 0.05, 0, 0], [0.55, 0.99, 4, 0.2, 0.2])
    return dict(initial=START.tolist(), start=start, end=check(), weights=w.tolist(), targets=len(n) * 36)


def params(fit, mode):
    s, c, b, h, r = fit["weights"]
    if mode == "fixed":
        s = ((1 - 2 * 0.2) * (1 - 2 * 0.03)) ** 2
        c = (1 - 2 * 0.03) ** 2
        b = np.log((1 + c) * (1 - s) / ((1 - c) * (1 + s)))
        h = 0.03
        r = 0.0
    if mode in ("static", "no_return"):
        r = 0.0
    if mode == "static":
        h = 0.0
    return [s, c, float(b), h, r]


def quant(p):
    return np.rint(-4 * np.log(p / p.max(1, keepdims=True))).clip(0, 63).astype(int)


def decode(z):
    return norm(np.exp(-z / 4))


def prices(p):
    return np.rint(1e6 * (p @ INC)).astype(int)


def advance(p, a, w, q, v):
    h, r = w[3:]
    post = norm(p * emission(w)[outcomes(q, v)])
    return (1 - h - r) * post + h / 15 + r * a


def simulate(ws, w, continuous=False):
    reports = np.array([s["reports"] for s in ws])
    order = np.array([s["order"] for s in ws])
    n = counts(reports[:, :4])
    p = a = anchor(n, w)
    q = np.empty((len(ws), 36, 3), int)
    v = np.empty_like(q)
    hist = []
    for t in range(36):
        if not continuous:
            z = quant(p)
            hist.append(z)
            p = decode(z)
        q[:, t] = old.choose(prices(p), order[:, t])
        v[:, t] = np.take_along_axis(reports[:, t + 4], q[:, t], 1)
        p = advance(p, a, w, q[:, t], v[:, t])
    return q, v, None if continuous else np.stack(hist + [quant(p)], axis=1)


def ranking(ws, q, v, weights, graph):
    cal = np.array([s["reports"][:4] for s in ws])
    groups = np.array([s["groups"][4:] for s in ws])
    n = counts(cal)
    anchors = {m: anchor(n, weights[m]) for m in RANK[:2]}
    p = anchors.copy()
    g = prev.base.prior.calibrated(cal, graph)
    count = 1 + (cal[:, :, old.LEFT] == cal[:, :, old.RIGHT]).sum(1)
    seen = np.full_like(count, 6)
    out = np.empty((len(ws), 36, len(RANK)), int)
    for t in range(36):
        good = (groups[:, t, old.LEFT] != groups[:, t, old.RIGHT])[:, TRIPLES].all(2)
        assert (good.sum(1) == 8).all()
        costs = []
        for m in RANK[:2]:
            dist = decode(quant(p[m]))
            costs.append(prices(dist))
            p[m] = advance(dist, anchors[m], weights[m], q[:, t], v[:, t])
        costs.extend([old.costs(g, graph), np.rint(1e6 * count / seen).astype(int)])
        for j, price in enumerate(costs):
            c = price[:, TRIPLES].sum(2)
            gap = c[good].reshape(-1, 8, 1) - c[~good].reshape(-1, 1, 12)
            out[:, t, j] = 2 * (gap > 0).sum((1, 2)) + (gap == 0).sum((1, 2))
        obs = prev.base.observe(q[:, t], v[:, t])
        g = old.tick(g, obs, graph)
        count += obs == 1
        seen += obs >= 0
    return out


def packed(n, z):
    return (
        [d for x in n[0].tolist() for d in divmod(x, 4)]
        + [d for x in z[0].tolist() for d in (x // 16, x // 4 % 4, x % 4)]
        + [2]
    )


def unpacked(d):
    return (
        np.array(d[:30]).reshape(1, 15, 2) @ [4, 1],
        np.array(d[30:75]).reshape(1, 15, 3) @ [16, 4, 1],
    )


def live(s, fit, arm, base):
    seed = s["seed"]
    src = world(seed)
    keys = src["keys"]
    loc = [j for j in range(96) if j not in keys][:76]
    person = Person(arm, seed, base)
    trace = []
    weights = fit["weights"]

    def mark(name, **extra):
        row = record(person, src, name)
        row.update(extra)
        trace.append(row)

    def write(idx, val):
        if idx:
            person.lesson(idx, val)
            assert person.events[-1]["written"]

    mark("birth")
    person.teach_rules([x[:3] for x in src["train"]], [x[-1] for x in src["train"]])
    mark("rules")
    write(keys[:8], src["values"][:8])
    mark("lesson")
    n = counts(np.array([s["reports"][:4]]))
    write(loc, packed(n, quant(anchor(n, weights))))
    mark("calibration")
    for t, (a, claim) in enumerate(s["messages"]):
        guard()
        digits = person.directions(loc).tolist()
        n, z = unpacked(digits)
        q = old.choose(prices(decode(z)), np.array([s["order"][t]]))[0].tolist()
        answers = [s["reports"][t + 4][q[0]]]
        if t == 18:
            write(loc[-1:], answers)
            mark("pending", query=q, proposal=[a, claim])
            answers[0] = int(person.directions(loc[-1:])[0])
            digits[-1] = answers[0]
        answers.extend(s["reports"][t + 4][j] for j in q[1:])
        new = packed(
            n, quant(advance(decode(z), anchor(n, weights), weights, np.array([q]), np.array([answers])))
        )
        edits = [j for j in range(76) if digits[j] != new[j]]
        write([loc[j] for j in edits], [new[j] for j in edits])
        if sum(answers) > 1:
            write([keys[a]], [claim])
        mark("message" + str(t), query=q, answers=answers)
    write(keys[8:], src["values"][8:])
    mark("continue")
    return trace


def summarize(rows, n):
    draws = np.random.default_rng(1183).integers(n, size=(5000, n))
    totals = {k: v.sum(0).tolist() for k, v in rows.items()}
    tests = {}
    for arm in old.ARMS:
        for m in METHODS[1:]:
            key = arm + "/" + m
            tests[key] = prev.compare(rows[arm + "/learn"][:, 2] - rows[key][:, 2], draws)
        for j, m in enumerate(RANK[1:], 1):
            values = rows[arm + "/ranking"]
            tests[arm + "/ranking/" + m] = prev.compare(values[:, 0] - values[:, j], draws)
    gates = {m: tests["switch/" + m]["ci"][1] < 0 for m in ("graph", "fixed", "frequency")}
    for m in ("graph", "fixed"):
        gates["ranking/" + m] = tests["switch/ranking/" + m]["ci"][1] < 0
    a, b = totals["switch/learn"], totals["switch/graph"]
    gates.update(false_accept=a[0] <= b[0], miss=a[1] <= b[1])
    for arm in ("stable", "return"):
        gates[arm] = tests[arm + "/graph"]["diff"] <= 0
    return dict(totals=totals, tests=tests, gates=gates, eligible=all(gates.values()) if n > 1 else None)


def main(dest, pilot):
    guard()
    dest.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    legacy = json.loads(prev.base.FIT.read_bytes())["fit"]
    last = json.loads((PRIOR / "results/report.json").read_bytes())["models"]
    log = logbook()
    (dest / "training.json.gz").write_bytes(gzip.compress(encode(log), mtime=0))
    fit = train(log)
    del log
    elapsed = time.perf_counter() - start
    weights = {m: params(fit, m) for m in MODES}
    print("fit", fit, elapsed, flush=True)
    seeds = [242999] if pilot else list(range(243000, 243128))
    rows = {}
    with (
        (dest / "events.jsonl.gz").open("xb") as raw,
        gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as stream,
    ):
        for arm in old.ARMS:
            ws = [old.scene(seed, arm) for seed in seeds]
            events = [dict() for _ in ws]
            for m in METHODS:
                guard()
                if m in MODES:
                    q, v, z = simulate(ws, weights[m], m == "float")
                elif m == "mixed":
                    q, v, z = prev.simulate(ws, legacy["graph"]["weights"], prev.params(last, m))
                else:
                    q, v, z = prev.base.simulate(ws, legacy, m)
                scores = old.score(ws, q, v)
                rows[arm + "/" + m] = scores
                for i, event in enumerate(events):
                    event[m] = [q[i].tolist(), v[i].tolist(), scores[i].tolist()]
                    if m in ("learn", "graph", "mixed"):
                        event[m].append(z[i].tolist())
                if m == "random":
                    rank = ranking(ws, q, v, weights, legacy["graph"]["weights"])
            lo = (
                np.zeros(len(seeds), int)
                if arm == "stable"
                else np.array([s["cut"] for s in ws]) + 10 * (arm == "return")
            )
            steps = np.arange({"stable": 36, "switch": 18, "return": 10}[arm])
            rows[arm + "/ranking"] = rank[np.arange(len(seeds))[:, None], lo[:, None] + steps].sum(1)
            for s, event, scores in zip(ws, events, rank):
                stream.write(encode([s, event, scores.tolist()]) + b"\n")
            print("scored", arm, len(ws), flush=True)
            if arm == "return":
                backbone = Backbone(public_seed(seeds[0]))
                traces = {
                    m: live(ws[0], fit, m, backbone if m == "core" else None)
                    for m in ("core", "gate_table")
                }
                save(dest / "core.json", traces)
    report = summarize(rows, len(seeds))
    upstream = json.loads((PRIOR / "results/report.json").read_bytes())["sources"]
    paths = [HERE / p for p in ("PLAN.md", "run1183.py", "audit.py")] + [PRIOR / "results/report.json"]
    paths.extend(
        old.ROOT / k if not k.startswith("core/") else old.prev.CORE / Path(k).name
        for k in upstream
        if not k.endswith("PLAN.md")
    )
    report.update(
        seeds=seeds,
        fit=fit,
        weights=weights,
        columns=old.COLUMNS,
        ranking_order=RANK,
        matchings=GROUPS.tolist(),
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
