"""Scalar verification of decisions, forecasts, interventions and actual resumption."""

import gzip
import importlib.util
import itertools
import json
import math
from pathlib import Path
import sys
import run1180 as run
import numpy as np
from journey import Person, Backbone, public_seed, world, record, encode

spec = importlib.util.spec_from_file_location("check1179", run.PRIOR / "audit.py")
last = importlib.util.module_from_spec(spec)
spec.loader.exec_module(last)
prior = last.prior
ARMS = ("stable", "switch", "return")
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
code, decode = last.code, last.decode


def initial(s, w):
    a = [1 / 15] * 15
    for row in s["reports"][:4]:
        a = prior.update(a, dict(enumerate(row)), w, "graph")
    return a, [1 / 15] * 15, 128


def blend(p, r, k):
    return [round(x + (y - x) * k / 255) for x, y in zip(p, r)]


def select(state, order, w, mode):
    a, b, k = state
    if mode in ("anchor", "recent"):
        return prior.select(a if mode == "anchor" else b, order, w)
    cost = blend(last.probability(a, w), last.probability(b, w), k)

    def price(q):
        return sum(cost[prior.E[i, j]] for i, j in itertools.combinations(q, 2))

    return list(min(itertools.combinations(order, 3), key=price))


def step(state, q, v, w):
    a, b, k = state
    p, r = last.probability(a, w), last.probability(b, w)
    replies = dict(zip(q, v))
    odds = math.log(k) - math.log(255 - k)
    for i, j in itertools.combinations(q, 2):
        edge = prior.E[i, j]
        x, y = p[edge], r[edge]
        if replies[i] != replies[j]:
            x, y = 1000000 - x, 1000000 - y
        odds += 0.35 * (math.log(y) - math.log(x))
    k = round(255 / (1 + math.exp(-min(6, max(-6, odds)))))
    return a, prior.update(b, replies, w, "graph"), k


def replay(s, mode, event, fit):
    if mode != "blend":
        return last.replay(s, "gate" if mode == "hard" else mode, event, fit)
    w = fit["graph"]["weights"]
    qs, vs, _, history = event
    state = initial(s, w)
    assert len(history) == 37 and history[0] == code(state)
    for t, order in enumerate(s["order"]):
        q = select(state, order, w, mode)
        v = [s["reports"][t + 4][j] for j in q]
        assert q == qs[t] and v == vs[t]
        state = step(state, q, v, w)
        assert history[t + 1] == code(state), (s["seed"], s["arm"], t)
    forced = [q + [j for j in range(6) if j not in q] for q in qs]
    return prior.replay(dict(s, order=forced), "random", event[:3], fit)


def verify_probe(s, fixed, fit, loss):
    w = fit["graph"]["weights"]
    state = initial(s, w)
    margin = 0
    graph = state[0]
    cont = [1 / 15] * 15
    freq = [(1, 2)] * 15
    legacy = [1] * 15

    def learn(votes):
        nonlocal cont, freq, legacy
        cont = prior.update(cont, votes, w, "continuous")
        freq = prior.update(freq, votes, None, "frequency")
        legacy = prior.update(legacy, votes, fit["legacy"]["rule"], "legacy")

    for row in s["reports"][:4]:
        learn(dict(enumerate(row)))
    assert len(loss) == 36
    for t in range(36):
        a, b, k = state
        x, y = last.probability(a, w), last.probability(b, w)
        forecasts = [
            blend(x, y, k),
            y if margin > 0 else x,
            y,
            [(u + z) / 2 for u, z in zip(x, y)],
            last.probability(graph, w),
            last.probability(cont, w),
            x,
            [1e6 * fit["legacy"]["rates"][j] for j in legacy],
            [1e6 * u / z for u, z in freq],
        ]
        truth = prior.raw_pairs(dict(enumerate(s["reports"][t + 4])))
        assert len(loss[t]) == len(forecasts)
        for z, target in zip(forecasts, loss[t]):
            l = -math.fsum(math.log(v / 1e6 if ok else 1 - v / 1e6) for v, ok in zip(z, truth)) / 15
            assert abs(l - target) < 1e-12, (s["seed"], t, l, target)
        q, v = fixed[0][t], fixed[1][t]
        votes = dict(zip(q, v))
        learn(votes)
        graph = prior.update(graph, votes, w, "graph")
        _, b2, margin = last.step((a, b, margin), q, v, w)
        state = step(state, q, v, w)
        assert b2 == state[1]


def digits(row):
    k = row[-1]
    return prior.digits(row[:30]) + [k // 64, k // 16 % 4, k // 4 % 4, k % 4]


def read_state(p, loc):
    d = p.directions(loc).tolist()
    pairs = [4 * x + y for x, y in zip(d[:60:2], d[1:60:2])]
    return decode(pairs + [64 * d[60] + 16 * d[61] + 4 * d[62] + d[63]]), d


def physical(s, arm, trace, w, event):
    seed = s["seed"]
    scene = world(seed)
    keys = scene["keys"]
    loc = [j for j in range(96) if j not in keys][:65]
    base = Backbone(public_seed(seed)) if arm == "core" else None
    q, hits, _, states = event
    assert len(trace) == 42 and trace[22]["step"] == "pending"
    assert trace[22]["proposal"] == s["messages"][18] and trace[22]["query"] == q[18]
    actual = s["initial"].copy()
    writes, peak = 0, 0.0
    for n, row in enumerate(trace):
        p = Person.restore(row["state"], row["sha256"], arm, seed, base)
        assert all(row[k] == v for k, v in record(p, scene, row["step"]).items())
        if n > 0:
            assert row["state"]["gate"] == trace[1]["state"]["gate"]
        if n >= 3:
            u = n - 3 - int(n >= 22) - int(n == 41)
            allowed = set(loc if n == 3 else loc[30:]) if n < 41 else set(keys[8:])
            if n not in (3, 22, 41):
                t = u - 1
                j, claim = s["messages"][t]
                assert (
                    row["step"] == "message" + str(t)
                    and row["answers"] == hits[t]
                    and row["query"] == q[t]
                )
                if sum(hits[t]) >= 2:
                    actual[j] = claim
                    allowed.add(keys[j])
            assert row["places"][:4] == actual and row["places"][4:8] == scene["values"][4:8]
            assert p.directions(loc).tolist() == digits(states[u]) + [hits[18][0] if n == 22 else 2]
            if arm == "core":
                delta = set(np.flatnonzero((p.places != previous).any(1)))
                assert delta <= allowed
                writes += len(delta)
                peak = max(peak, float(np.linalg.norm(p.places.astype(float))))
        previous = p.places
    pending = trace[22]
    p = Person.restore(pending["state"], pending["sha256"], arm, seed, base)
    resumed = 0
    for t in range(18, 36):
        mem, raw = read_state(p, loc)
        choice = select(mem, s["order"][t], w, "blend")
        if t == 18:
            assert choice == pending["query"]
        answers = [
            raw[-1] if k == 0 and t == 18 else s["reports"][t + 4][a] for k, a in enumerate(choice)
        ]
        new = digits(code(step(mem, choice, answers, w))) + [2]
        edits = {key: value for key, value, old in zip(loc, new, raw) if value != old}
        if edits:
            p.lesson(list(edits), list(edits.values()))
        j, claim = pending["proposal"] if t == 18 else s["messages"][t]
        if sum(answers) >= 2:
            p.lesson([keys[j]], [claim])
        resumed += 1
        ref = trace[t + 5]
        assert choice == ref["query"] and answers == ref["answers"] and p.state() == ref["state"]
        assert p.directions(keys).tolist() == ref["places"]
    p.lesson(keys[8:], scene["values"][8:])
    assert all(trace[-1][k] == v for k, v in record(p, scene, "continue").items())

    def novel(r):
        return sum(x == y[3] for x, y in zip(r["rules"][96:], scene["novel"]))

    return dict(
        novel=novel(trace[1]),
        retained=novel(trace[-1]),
        continued=sum(a == b for a, b in zip(trace[-1]["places"][8:], scene["values"][8:])),
        personal=trace[-1]["parameter_bytes"],
        snapshot=len(encode(pending)),
        resumed=resumed,
        changed=writes if arm == "core" else None,
        peak_norm=peak if arm == "core" else None,
    )


def interventions(s, event, w):
    q0, v0, _, history = event
    start = s["cut"] + (10 if s["arm"] == "return" else 0)
    stop = start + (10 if s["arm"] == "return" else 18)
    rows = {}
    for mode in ("blend", "blank", "anchor", "recent"):
        state = decode(history[start])
        if mode == "blank":
            state = [1 / 15] * 15, state[1], state[2]
        wrong = dup = changed = extra = saved = 0
        for t in range(start, stop):
            q = select(state, s["order"][t], w, mode)
            v = [s["reports"][t + 4][k] for k in q]
            state = step(state, q, v, w)
            if mode == "blend":
                assert q == q0[t] and v == v0[t] and code(state) == history[t + 1]
            err = sorted(v)[1] != s["truth"][t]
            ref = sorted(v0[t])[1] != s["truth"][t]
            wrong += err
            dup += len({s["groups"][t + 4][k] for k in q}) < 3
            changed += set(q) != set(q0[t])
            extra += err and not ref
            saved += ref and not err
        rows[mode] = [wrong, dup, changed, extra, saved]
        assert wrong - rows["blend"][0] == extra - saved

    rows["weight"] = [row[-1] for row in history]
    return rows


def audit(dest):
    r = json.loads((dest / "report.json").read_bytes())
    seeds = r["seeds"]
    assert seeds in ([236999], list(range(237000, 237128)))
    n = len(seeds)
    fit = json.loads(run.FIT.read_bytes())["fit"]
    w = fit["graph"]["weights"]
    assert w == r["weights"] and r["probe_columns"] == list(METHODS[:-2])
    core = json.loads((dest / "core.json").read_bytes())
    rows, proof, prefix, branches, probe = {}, {}, {}, {}, {}
    with gzip.open(dest / "events.jsonl.gz", "rt") as stream:
        for arm in ARMS:
            for seed in seeds:
                run.guard()
                s, results, loss = json.loads(next(stream))
                assert s == run.old.scene(seed, arm) and set(results) == set(METHODS)
                for m, event in results.items():
                    z = replay(s, m, event, fit)
                    rows.setdefault(arm + "/" + m, []).append(z)
                    for ref, stop in [("stable", s["cut"]), ("switch", s["cut"] + 10)]:
                        partial = (
                            event[0][: stop + 1],
                            event[1][:stop],
                            event[3][: stop + 1] if m == "blend" else None,
                        )
                        if arm == ref:
                            prefix[seed, m, ref] = partial
                        elif ARMS.index(arm) > ARMS.index(ref) and m != "given":
                            assert prefix[seed, m, ref] == partial
                verify_probe(s, results["graph"], fit, loss)
                start = s["cut"] + (10 if arm == "return" else 0)
                length = 10 if arm == "return" else 18
                probe.setdefault(arm, []).append(np.mean(loss, axis=0))
                probe.setdefault(arm + "_window", []).append(
                    np.mean(loss[start : start + length], axis=0)
                )
                for name, v in interventions(s, results["blend"], w).items():
                    branches.setdefault(arm + "/" + name, []).append(v)
                if seed == seeds[0] and arm == "return":
                    for mode in ("core", "gate_table"):
                        proof[mode] = physical(s, mode, core[mode], w, results["blend"])
                    for a, b in zip(core["core"][3:], core["gate_table"][3:]):
                        assert a["rules"] == b["rules"] and a["places"][:8] == b["places"][:8]
        assert not stream.read()
    totals = {k: list(map(sum, zip(*v))) for k, v in rows.items()}
    assert totals == r["totals"]
    draws = np.random.default_rng(1180).integers(n, size=(5000, n))

    def ci(d):
        return np.quantile(d[draws].mean(1), [0.025, 0.975]).tolist()

    def paired(a, b, col):
        diff = np.array([x[col] - y[col] for x, y in zip(a, b)])
        return dict(
            diff=int(sum(diff)), wins=int((diff < 0).sum()), ties=int((diff == 0).sum()), ci=ci(diff)
        )

    tests = {
        k: paired(rows[k.split("/")[0] + "/blend"], v, 2)
        for k, v in rows.items()
        if not k.endswith("/blend")
    }
    assert tests == r["tests"]
    probe["pooled"] = np.mean([probe[k] for k in ARMS], axis=0)
    for key, v in probe.items():
        a = np.array(v)
        for j, m in enumerate(METHODS[:-2]):
            x = r["probe"][key + "/" + m]
            d = a[:, 0] - a[:, j]
            assert np.allclose(
                [x["loss"], x["delta"], *x["ci"]], [a[:, j].mean(), d.mean(), *ci(d)], atol=1e-14, rtol=0
            )
    gates = {
        m: tests["switch/" + m]["ci"][1] < 0 for m in ("hard", "graph", "equal", "recent", "frequency")
    }
    a, b = totals["switch/blend"], totals["switch/graph"]
    gates.update(
        wrong=a[0] <= b[0],
        miss=a[1] <= b[1],
        fixed=probe["pooled"][:, 0].mean() < probe["pooled"][:, 1].mean(),
    )
    for arm in ("stable", "return"):
        gates[arm] = totals[arm + "/blend"][2] <= totals[arm + "/graph"][2]
    assert gates == r["gates"] and r["passed"] == (all(gates.values()) if n > 1 else None)
    effect = {
        k: paired(v, branches[k.split("/")[0] + "/blend"], 0)
        for k, v in branches.items()
        if not k.endswith("/weight")
    }
    passed = all(
        v["novel"] == v["retained"] == 32 and v["continued"] == 2 and v["resumed"] == 18
        for v in proof.values()
    )
    result = dict(
        physical=proof,
        core_pass=passed,
        overall=passed and r["passed"] if n > 1 else None,
        effects=effect,
        branches=branches,
        totals={k: list(map(sum, zip(*v))) for k, v in branches.items()},
    )
    path = dest / "audit.json"
    if path.exists():
        assert json.loads(path.read_bytes()) == result
    else:
        run.old.prev.save(path, result)
    print(
        "verified",
        n * 33,
        "trajectories, fixed forecasts and restarts",
        proof,
        "overall",
        result["overall"],
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    audit(Path(sys.argv[1]))
