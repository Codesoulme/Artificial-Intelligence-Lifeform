"""Independent scalar replay and accounting for each handover and crossed history."""

import gzip
import importlib.util
import itertools
import json
from pathlib import Path
import sys
import run1181 as run
import numpy as np

spec = importlib.util.spec_from_file_location("check1180", run.PRIOR / "audit.py")
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)
old = check.prior
CHOICES = ("blend", "graph", "equal", "recent", "frequency")
SOURCES = CHOICES + ("random",)
ARMS = ("stable", "switch", "return")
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


def code(q):
    a, b, c = q
    return (a * 6 + b) * 6 + c


def risk(s, t, q):
    group = s["groups"][t + 4]
    labels = s["reports"][t + 4]
    return [int(len({group[j] for j in q}) < 3), int(sorted(labels[j] for j in q)[1] != s["truth"][t])]


def choose(cost, order):
    def value(q):
        a, b, c = q
        return cost[old.E[a, b]] + cost[old.E[b, c]] + cost[old.E[c, a]]

    return list(min(itertools.combinations(order, 3), key=value))


def crossed(s, log, src, w):
    soft = check.initial(s, w)
    graph = soft[0]
    counts = [(1, 2)] * 15
    for replies in s["reports"][:4]:
        counts = old.update(counts, dict(enumerate(replies)), None, "frequency")
    fixed = log["actual"][src]
    records = log["cross"][src]
    assert len(records) == 5 and all(len(v) == 36 for v in records)
    start, n = {"stable": (0, 36), "switch": (s["cut"], 18), "return": (s["cut"] + 10, 10)}[s["arm"]]
    values = np.zeros((5, 2), int)
    timeline = []
    for t, order in enumerate(s["order"]):
        a, b, k = soft
        x = check.last.probability(a, w)
        y = check.last.probability(b, w)
        candidates = [
            choose(p, order)
            for p in (
                check.blend(x, y, k),
                check.last.probability(graph, w),
                [u + v for u, v in zip(x, y)],
                y,
                [round(1e6 * j / i) for j, i in counts],
            )
        ]
        assert [code(q) for q in candidates] == [v[t] for v in records]
        q, v = fixed[0][t], fixed[1][t]
        assert q == (order[:3] if src == "random" else candidates[CHOICES.index(src)])
        if start <= t < start + n:
            scores = np.array([risk(s, t, q0) for q0 in candidates])
            values += scores
            timeline.append(scores[0] - scores[1])
        replies = dict(zip(q, v))
        counts = old.update(counts, replies, None, "frequency")
        soft = check.step(soft, q, v, w)
        graph = old.update(graph, replies, w, "graph")
    if src != "random":
        assert values[CHOICES.index(src)].tolist() == [fixed[2][3], fixed[2][2]]
    return values, np.array(timeline)


def paths(s, log, prefix, w, instant):
    suffix = "blend" if prefix == "graph" else "graph"
    sign = 1 if prefix == "graph" else -1
    cut = s["cut"]
    actual = log["actual"]
    codes = log["paths"][prefix]
    assert len(codes) == 37 and all(len(q) == 36 for q in codes)
    assert codes[0] == list(map(code, actual[suffix][0])) and codes[36] == list(
        map(code, actual[prefix][0])
    )
    # Cache verified prefix states. At a handover only the suffix state is needed.
    initial = check.initial(s, w)
    state = initial if suffix == "blend" else initial[0]
    original = actual[prefix][0]
    prefix_risk = [risk(s, t, q) for t, q in enumerate(original)]
    outcomes = []
    for k, path in enumerate(codes):
        assert path[:k] == codes[36][:k]
        scores = prefix_risk[:k]
        saved = state
        for t in range(k, 36):
            order = s["order"][t]
            q = (
                check.select(saved, order, w, "blend")
                if suffix == "blend"
                else old.select(saved, order, w)
            )
            assert code(q) == path[t], (s["seed"], prefix, k, t)
            v = [s["reports"][t + 4][i] for i in q]
            scores.append(risk(s, t, q))
            saved = (
                check.step(saved, q, v, w)
                if suffix == "blend"
                else old.update(saved, dict(zip(q, v)), w, "graph")
            )
        outcomes.append(scores[cut : cut + 18])
        if k < 36:
            q, v = original[k], actual[prefix][1][k]
            state = (
                check.step(state, q, v, w)
                if suffix == "blend"
                else old.update(state, dict(zip(q, v)), w, "graph")
            )
    # Direct differences of endpoint totals and boundary totals, without the vectorized mask.
    z = np.array(outcomes)
    total = lambda i: z[i].sum(0)
    before = sign * (total(0) - total(cut))
    own = sign * (total(0) - total(36))
    assert np.array_equal(total(cut + 18), total(36))
    assert own.tolist() == [actual["blend"][2][i] - actual["graph"][2][i] for i in (3, 2)]
    blocks = []
    for i in range(18):
        start = cut + i
        assert np.array_equal(sign * (z[start, i] - z[start + 1, i]), instant[i])
    for i in (0, 6, 12):
        now = instant[i : i + 6].sum(0)
        later = sign * (total(cut + i) - total(cut + i + 6)) - now
        blocks.extend((now, later))
    now = instant.sum(0)
    return [before, now, own - before - now, own, *blocks]


def audit(dest):
    report = json.loads((dest / "report.json").read_bytes())
    fit = json.loads(run.base.FIT.read_bytes())["fit"]
    w = fit["graph"]["weights"]
    seeds = report["seeds"]
    n = len(seeds)
    assert seeds in ([238999], list(range(239000, 239128))) and report["weights"] == w
    assert report["choosers"] == list(CHOICES) and report["metrics"] == ["same", "error"]
    logs = json.loads((dest / "core.json").read_bytes())
    rows, proof, starts = {}, {}, {}

    def add(key, z):
        rows.setdefault(key, []).append(z)

    with gzip.open(dest / "events.jsonl.gz", "rt") as stream:
        for arm in ARMS:
            for seed in seeds:
                run.guard()
                s, log = json.loads(next(stream))
                assert s == run.old.scene(seed, arm)
                assert set(log["actual"]) == set(SOURCES + ("given",)) and set(log["cross"]) == set(
                    SOURCES
                )
                assert set(log["paths"]) == ({"blend", "graph"} if arm == "switch" else set())
                for m, event in log["actual"].items():
                    z = check.replay(s, m, event, fit)
                    add(arm + "/actual/" + m, z)
                    for ref, stop in [("stable", s["cut"]), ("switch", s["cut"] + 10)]:
                        values = (
                            event[0][: stop + 1],
                            event[1][:stop],
                            event[3][: stop + 1] if len(event) > 3 else None,
                        )
                        if arm == ref:
                            starts[seed, m, ref] = values
                        elif ARMS.index(arm) > ARMS.index(ref) and m != "given":
                            assert starts[seed, m, ref] == values
                for src in SOURCES:
                    values, instant = crossed(s, log, src, w)
                    for m, value in zip(CHOICES, values):
                        add(arm + "/cross/" + src + "/" + m, value)
                    if arm == "switch" and src in ("blend", "graph"):
                        parts = paths(s, log, src, w, instant)
                        for term, part in zip(TERMS, parts):
                            add("switch/path/" + src + "/" + term, part)
                if seed == seeds[0] and arm == "return":
                    for kind in ("core", "gate_table"):
                        proof[kind] = check.physical(s, kind, logs[kind], w, log["actual"]["blend"])
                    for a, b in zip(logs["core"][3:], logs["gate_table"][3:]):
                        assert a["rules"] == b["rules"] and a["places"][:8] == b["places"][:8]
            print("verified", arm, n, flush=True)
        assert not stream.read()
    rows = {k: np.array(v) for k, v in rows.items()}
    assert report["totals"] == {k: v.sum(0).tolist() for k, v in rows.items()}
    draws = np.random.default_rng(1181).integers(n, size=(5000, n))
    effects = {}

    def compare(k, d):
        effects[k] = dict(
            diff=int(sum(d)),
            wins=int((d < 0).sum()),
            ties=int((d == 0).sum()),
            ci=np.quantile(d[draws].mean(1), [0.025, 0.975]).tolist(),
        )

    for k, v in rows.items():
        arm, kind, *names = k.split("/")
        if kind == "actual" and names[0] != "blend":
            gap = rows[arm + "/actual/blend"] - v
            compare(k + "/same", gap[:, 3])
            compare(k + "/error", gap[:, 2])
        if kind == "cross" and names[1] == "graph":
            stem = arm + "/cross/" + names[0] + "/"
            gap = rows[stem + "blend"] - v
            compare(stem + "same", gap[:, 0])
            compare(stem + "error", gap[:, 1])
        if kind == "path":
            compare(k + "/same", v[:, 0])
            compare(k + "/error", v[:, 1])
    assert report["effects"] == effects
    tests = {k: effects["switch/cross/" + k + "/same"]["ci"][1] < 0 for k in SOURCES}
    replication = tests["graph"] and effects["switch/actual/graph/same"]["diff"] >= 0
    gates = {
        k: effects["switch/actual/" + k + "/error"]["ci"][1] < 0 for k in ("equal", "frequency", "graph")
    }
    b, g = [rows["switch/actual/" + m].sum(0) for m in ("blend", "graph")]
    gates.update(false_accept=b[0] <= g[0], miss=b[1] <= g[1])
    for arm in ("stable", "return"):
        gates[arm] = rows[arm + "/actual/blend"][:, 2].sum() <= rows[arm + "/actual/graph"][:, 2].sum()
    assert gates == report["gates"]
    for k, v in [
        ("replication", replication),
        ("transfer", all(tests.values())),
        ("eligible", all(gates.values())),
    ]:
        assert report[k] == (v if n > 1 else None)
    ok = all(
        v["novel"] == v["retained"] == 32 and v["continued"] == 2 and v["resumed"] == 18
        for v in proof.values()
    )
    result = dict(
        physical=proof,
        core_pass=ok,
        adopt=bool(ok and report["eligible"]) if n > 1 else None,
        actual=n * 21,
        common_history_steps=n * 3 * 6 * 5 * 36,
        handover_paths=n * 74,
        terms={k: v.tolist() for k, v in rows.items() if "/path/" in k},
    )
    file = dest / "audit.json"
    if file.exists():
        assert json.loads(file.read_bytes()) == result
    else:
        run.save(file, result)
    print("physical", proof, "adopt", result["adopt"])


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    audit(Path(sys.argv[1]))
