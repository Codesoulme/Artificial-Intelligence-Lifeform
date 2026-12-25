"""Audit selected training examples, learned mixtures, diagnostics and restart using scalar arithmetic."""

import gzip
import importlib.util
import itertools
import json
import math
from pathlib import Path
import sys
import run1182 as run
import numpy as np
from journey import Person, Backbone, public_seed, world, record, encode

spec = importlib.util.spec_from_file_location("check1180", run.PRIOR / "audit.py")
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)
old = check.prior
code, step, digits, read_state = check.code, check.step, check.digits, check.read_state
ARMS = ("stable", "switch", "return")
TRAINED = ("mixed", "uniform", "constant", "masked")
PROBES = TRAINED + ("blend", "graph", "equal", "recent")
METHODS = PROBES + ("frequency", "random", "given")
HELD = ("blend", "equal", "frequency")


def inputs(state):
    a, b, k = state
    common = (
        sum(abs(x - y) for x, y in zip(a, b)) / 15,
        sum(x * x for x in a) / 15,
        sum(y * y for y in b) / 15,
    )
    return [
        (1, (2 * k - 255) / 255, x, y, abs(x - y), x * x, y * y, x * y, *common) for x, y in zip(a, b)
    ]


def weights(fit, name):
    if name == "masked":
        w = fit["mixed"]["weights"].copy()
        w[1] = 0.0
        return w
    return fit[name]["weights"]


def coefficient(features, theta):
    return 1 / (1 + math.exp(-sum(x * y for x, y in zip(features, theta))))


def predict(state, w, theta):
    a, b, _ = state
    x, y = check.last.probability(a, w), check.last.probability(b, w)
    z = [coefficient(row, theta) for row in inputs(state)]
    return [round(p + (r - p) * k) for p, r, k in zip(x, y, z)], sum(z) / 15


def select(state, order, w, theta):
    p, _ = predict(state, w, theta)

    def cost(q):
        a, b, c = q
        return p[old.E[a, b]] + p[old.E[b, c]] + p[old.E[c, a]]

    return list(min(itertools.combinations(order, 3), key=cost))


def training(dest, models, w):
    log = json.loads(gzip.decompress((dest / "training.json.gz").read_bytes()))
    assert set(log) == {"cal", "mixed", "uniform"} and len(log["cal"]) == 387
    totals = {m: [0.0, 0.0] for m in models}
    for i in range(387):
        if i % 16 == 0:
            run.guard()
        s = run.old.scene(240000 + i, ARMS[i % 3])
        assert log["cal"][i] == s["reports"][:4]
        for cohort in ("mixed", "uniform"):
            mode = ("graph", "recent", "random")[i // 3 % 3] if cohort == "mixed" else "random"
            q, v = [z[i] for z in log[cohort]]
            assert len(q) == len(v) == 36
            state = check.initial(s, w)
            graph = state[0]
            for t, order in enumerate(s["order"]):
                pred = (
                    order[:3]
                    if mode == "random"
                    else old.select(graph if mode == "graph" else state[1], order, w)
                )
                assert pred == q[t] and [s["reports"][t + 4][j] for j in pred] == v[t]
                replies = dict(zip(pred, v[t]))
                rows = inputs(state)
                x, y = [check.last.probability(z, w) for z in state[:2]]
                for a, b in itertools.combinations(pred, 2):
                    k = old.E[a, b]
                    for m in (("mixed", "constant") if cohort == "mixed" else ("uniform",)):
                        for j, weight in enumerate((0.5, coefficient(rows[k], weights(models, m)))):
                            p = ((1 - weight) * x[k] + weight * y[k]) / 1e6
                            totals[m][j] -= math.log(p if replies[a] == replies[b] else 1 - p)
                graph = old.update(graph, replies, w, "graph")
                state = step(state, pred, v[t], w)
    for m, z in totals.items():
        assert models[m]["targets"] == 41796
        for j, key in enumerate(("start", "end")):
            loss, err = models[m][key]
            assert err < 1e-7 and abs(z[j] / 41796 - loss) < 1e-10
    print("training logs and endpoint losses verified", flush=True)


def replay(s, m, event, fit, models):
    if m not in TRAINED:
        return check.replay(s, m, event, fit)
    w = fit["graph"]["weights"]
    state = check.initial(s, w)
    theta = weights(models, m)
    qs, vs = event[:2]
    if m == "mixed":
        assert len(event[3]) == 37 and event[3][0] == code(state)
    for t, order in enumerate(s["order"]):
        q = select(state, order, w, theta)
        v = [s["reports"][t + 4][j] for j in q]
        assert qs[t] == q and vs[t] == v, (s["seed"], s["arm"], m, t)
        state = step(state, q, v, w)
        if m == "mixed":
            assert event[3][t + 1] == code(state)
    forced = [q + [j for j in range(6) if j not in q] for q in qs]
    return old.replay(dict(s, order=forced), "random", event[:3], fit)


def verify_probe(s, event, data, models, w):
    loss, means = data
    assert len(loss) == len(means) == 36
    state = check.initial(s, w)
    graph = state[0]
    for t in range(36):
        a, b, k = state
        x, y = check.last.probability(a, w), check.last.probability(b, w)
        forecasts = []
        for m in TRAINED:
            p, z = predict(state, w, weights(models, m))
            if m == "mixed":
                assert abs(means[t] - z) < 1e-12
            forecasts.append(p)
        forecasts.extend(
            [
                check.blend(x, y, k),
                check.last.probability(graph, w),
                [(u + v) / 2 for u, v in zip(x, y)],
                y,
            ]
        )
        truth = old.raw_pairs(dict(enumerate(s["reports"][t + 4])))
        assert len(loss[t]) == len(PROBES)
        for forecast, ref in zip(forecasts, loss[t]):
            value = (
                -math.fsum(math.log((p if ok else 1e6 - p) / 1e6) for p, ok in zip(forecast, truth)) / 15
            )
            assert abs(value - ref) < 1e-12, (s["seed"], t, value, ref)
        q, v = event[0][t], event[1][t]
        graph = old.update(graph, dict(zip(q, v)), w, "graph")
        state = step(state, q, v, w)


def physical(s, arm, trace, w, event, theta):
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
        choice = select(mem, s["order"][t], w, theta)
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


def audit(dest):
    report = json.loads((dest / "report.json").read_bytes())
    fit = json.loads(run.base.FIT.read_bytes())["fit"]
    w = fit["graph"]["weights"]
    models = report["models"]
    assert set(models) == {"mixed", "uniform", "constant"}
    assert [len(models[m]["weights"]) for m in TRAINED[:3]] == [11, 11, 1]
    seeds = report["seeds"]
    n = len(seeds)
    assert (
        seeds in ([240999], list(range(241000, 241128)))
        and w == report["weights"]
        and report["probe_columns"] == list(PROBES)
    )
    training(dest, models, w)
    logs = json.loads((dest / "core.json").read_bytes())
    rows, proof, prefix, probe = {}, {}, {}, {}
    with gzip.open(dest / "events.jsonl.gz", "rt") as stream:
        for arm in ARMS:
            for seed in seeds:
                run.guard()
                s, log = json.loads(next(stream))
                assert s == run.old.scene(seed, arm)
                assert set(log["actual"]) == set(METHODS) and set(log["held"]) == set(HELD)
                for m, event in log["actual"].items():
                    z = replay(s, m, event, fit, models)
                    rows.setdefault(arm + "/" + m, []).append(z)
                    for ref, stop in [("stable", s["cut"]), ("switch", s["cut"] + 10)]:
                        part = (
                            event[0][: stop + 1],
                            event[1][:stop],
                            event[3][: stop + 1] if len(event) > 3 else None,
                        )
                        if arm == ref:
                            prefix[seed, m, ref] = part
                        elif ARMS.index(arm) > ARMS.index(ref) and m != "given":
                            assert prefix[seed, m, ref] == part
                start = s["cut"] + (10 if arm == "return" else 0)
                length = 10 if arm == "return" else 18
                for src in HELD:
                    data = log["held"][src]
                    verify_probe(s, log["actual"][src], data, models, w)
                    probe.setdefault(arm + "/" + src, []).append(np.mean(data[0], axis=0))
                    probe.setdefault(arm + "_window/" + src, []).append(
                        np.mean(data[0][start : start + length], axis=0)
                    )
                if seed == seeds[0] and arm == "return":
                    for kind in ("core", "gate_table"):
                        proof[kind] = physical(
                            s, kind, logs[kind], w, log["actual"]["mixed"], weights(models, "mixed")
                        )
                    for a, b in zip(logs["core"][3:], logs["gate_table"][3:]):
                        assert a["rules"] == b["rules"] and a["places"][:8] == b["places"][:8]
            print("verified", arm, n, flush=True)
        assert not stream.read()
    rows = {k: np.array(v) for k, v in rows.items()}
    totals = {k: v.sum(0).tolist() for k, v in rows.items()}
    assert report["totals"] == totals
    draws = np.random.default_rng(1182).integers(n, size=(5000, n))

    def ci(x):
        return np.percentile(x[draws].mean(1), [2.5, 97.5]).tolist()

    tests = {}
    for k, v in rows.items():
        if not k.endswith("/mixed"):
            diff = rows[k.split("/")[0] + "/mixed"][:, 2] - v[:, 2]
            tests[k] = dict(
                diff=int(sum(diff)), wins=int((diff < 0).sum()), ties=int((diff == 0).sum()), ci=ci(diff)
            )
    assert tests == report["tests"]
    for src in HELD:
        probe[src] = np.mean([probe[arm + "/" + src] for arm in ARMS], axis=0)
    probe["all"] = np.mean([probe[src] for src in HELD], axis=0)
    for key, records in probe.items():
        x = np.array(records)
        for j, m in enumerate(PROBES):
            ref = report["probe"][key + "/" + m]
            d = x[:, 0] - x[:, j]
            assert np.allclose(
                [ref["loss"], ref["diff"], *ref["ci"]],
                [x[:, j].mean(), d.mean(), *ci(d)],
                atol=1e-14,
                rtol=0,
            )
    gates = {k: tests["switch/" + k]["ci"][1] < 0 for k in ("graph", "blend", "frequency")}
    a, b = totals["switch/mixed"], totals["switch/graph"]
    gates.update(false_accept=a[0] <= b[0], miss=a[1] <= b[1])
    for arm in ("stable", "return"):
        gates[arm] = totals[arm + "/mixed"][2] <= totals[arm + "/graph"][2]
    gates["transfer"] = all(ci(probe[k][:, 0] - probe[k][:, j])[1] < 0 for k in HELD for j in (2, 4))
    gates["diversity"] = ci(probe["all"][:, 0] - probe["all"][:, 1])[1] < 0
    assert gates == report["gates"] and report["eligible"] == (all(gates.values()) if n > 1 else None)
    ok = all(
        v["novel"] == v["retained"] == 32 and v["continued"] == 2 and v["resumed"] == 18
        for v in proof.values()
    )
    result = dict(
        physical=proof,
        core_pass=ok,
        adopt=bool(ok and report["eligible"]) if n > 1 else None,
        trajectories=n * 33,
        training_pairs_per_fit=41796,
        probe_pairs_per_method=n * 3 * 3 * 36 * 15,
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
