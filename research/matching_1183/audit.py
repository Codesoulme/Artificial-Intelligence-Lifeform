"""Recompute signed correlations, choices, rankings and a real restart independently."""

import gzip, importlib.util, itertools, json, math, sys
from pathlib import Path
import run1183 as run
import numpy as np
from journey import Backbone, Person, public_seed, world, record, encode

spec = importlib.util.spec_from_file_location("check1182", run.PRIOR / "audit.py")
prev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prev)
old = prev.old
ARMS = ("stable", "switch", "return")
MODES = ("learn", "fixed", "no_return", "static", "float")
METHODS = MODES + ("graph", "mixed", "recent", "frequency", "random", "given")
RANK = ("learn", "fixed", "graph", "frequency")


def partitions(nodes):
    if not nodes:
        yield ()
        return
    for j in nodes[1:]:
        for tail in partitions([k for k in nodes[1:] if k != j]):
            yield (old.E[nodes[0], j],) + tail


MATCH = list(partitions(list(range(6))))
CONTAIN = [[i for i, edges in enumerate(MATCH) if j in edges] for j in range(15)]
TRIPS = list(itertools.combinations(range(6), 3))
INDEX = {t: [old.E[pair] for pair in itertools.combinations(t, 2)] for t in TRIPS}


def count(cal):
    a = [sum(row[i] == row[j] for row in cal) for i, j in old.EDGES]
    return [sum(a[k] for k in edges) for edges in MATCH]


def normalize(x):
    total = sum(x)
    return [y / total for y in x]


def prior(n, w):
    return normalize([math.exp(w[2] * x) for x in n])


def digits(n, z):
    return old.digits(n) + [x for k in z for x in [k >> 4, k >> 2 & 3, k & 3]]


def quant(p):
    top = math.log(max(p))
    return [min(63, round(4 * (top - math.log(x)))) for x in p]


def decode(z):
    return normalize([math.exp(-x * 0.25) for x in z])


def update(p, a, w, q, v):
    s, c, b, h, r = w
    signs = [1 if v[i] == v[j] else -1 for i, j in ((0, 1), (0, 2), (1, 2))]
    likelihood = [(1 + s * sum(signs)) / 4] * 15
    for pair, sign in zip(itertools.combinations(q, 2), signs):
        for k in CONTAIN[old.E[pair]]:
            likelihood[k] += (c - s) * sign / 4
    joint = [x * y for x, y in zip(p, likelihood)]
    z = sum(joint)
    return [(1 - r - h) * x / z + r * y + h / 15 for x, y in zip(joint, a)], z


def prices(p):
    return [round(sum(p[i] for i in ids) * 1000000) for ids in CONTAIN]


def pick(cost, order):
    def value(t):
        return sum(cost[old.E[i, j]] for i, j in itertools.combinations(t, 2))

    return list(min(itertools.combinations(order, 3), key=value))


def verify_training(dest, r):
    log = json.loads(gzip.decompress((dest / "training.json.gz").read_bytes()))
    fit = r["fit"]
    ws = r["weights"]
    assert len(log) == 384 and fit["targets"] == 13824 and fit["initial"] == [0.2, 0.7, 1, 0.04, 0.02]
    assert [list(g) for g in MATCH] == r["matchings"]
    s, c, b, h, ret = fit["weights"]
    assert (
        ws["learn"] == ws["float"] == fit["weights"]
        and ws["static"] == [s, c, b, 0, 0]
        and ws["no_return"] == [s, c, b, h, 0]
    )
    y = 1 - 2 * (0.2 * 0.97 + 0.8 * 0.03)
    same = 1 - 4 * 0.03 * 0.97
    assert np.allclose(
        ws["fixed"],
        [y * y, same, math.log((1 + same) / (1 - same)) - math.log((1 + y * y) / (1 - y * y)), 0.03, 0],
        atol=1e-14,
        rtol=0,
    )
    sums = [0.0, 0.0]
    for i, (cal, qs, vs) in enumerate(log):
        if i % 16 == 0:
            run.guard()
        scene = run.old.scene(242000 + i, ARMS[i % 3])
        assert cal == scene["reports"][:4] and qs == [o[:3] for o in scene["order"]]
        assert vs == [[scene["reports"][t + 4][j] for j in q] for t, q in enumerate(qs)]
        for k, w in enumerate((fit["initial"], fit["weights"])):
            p = a = prior(count(cal), w)
            for q, v in zip(qs, vs):
                p, z = update(p, a, w, q, v)
                sums[k] -= math.log(z)
    for x, key in zip(sums, ("start", "end")):
        assert abs(x / 13824 - fit[key]["loss"]) < 1e-10 and max(fit[key]["gradient_errors"]) < 1e-7
    print("training checked", flush=True)


def replay(scene, m, event, fit, models, params):
    if m not in MODES:
        return prev.replay(scene, m, event, fit, models)
    w = params[m]
    qs, vs = event[:2]
    p = a = prior(count(scene["reports"][:4]), w)
    assert len(qs) == len(vs) == 36
    if m == "learn":
        assert len(event[3]) == 37
    for t, order in enumerate(scene["order"]):
        if m != "float":
            z = quant(p)
            p = decode(z)
            if m == "learn":
                assert z == event[3][t]
        q = pick(prices(p), order)
        v = [scene["reports"][t + 4][j] for j in q]
        assert q == qs[t] and v == vs[t], (scene["seed"], scene["arm"], m, t, q, qs[t])
        p, _ = update(p, a, w, q, v)
    if m == "learn":
        assert quant(p) == event[3][-1]
    forced = [q + [j for j in range(6) if j not in q] for q in qs]
    return old.replay(dict(scene, order=forced), "random", event[:3], fit)


def rank(scene, event, ref, ws, g):
    cal = scene["reports"][:4]
    n = count(cal)
    anchors = [prior(n, ws[m]) for m in RANK[:2]]
    ps = list(anchors)
    graph = [1 / 15] * 15
    freq = [(1, 2)] * 15
    for row in cal:
        replies = dict(enumerate(row))
        graph = old.update(graph, replies, g, "graph")
        freq = old.update(freq, replies, None, "frequency")
    assert len(ref) == 36
    for t, (q, v) in enumerate(zip(*event[:2])):
        pp = [decode(quant(p)) for p in ps]
        costs = [prices(p) for p in pp] + [
            prev.check.last.probability(graph, g),
            [round(1e6 * x / y) for x, y in freq],
        ]
        groups = scene["groups"][t + 4]
        good = [len({groups[j] for j in trip}) == 3 for trip in TRIPS]
        assert sum(good) == 8
        ranks = []
        for cost in costs:
            values = [sum(cost[k] for k in INDEX[tup]) for tup in TRIPS]
            a = [x for x, y in zip(values, good) if y]
            b = [x for x, y in zip(values, good) if not y]
            ranks.append(sum((x >= y) + (x > y) for x in a for y in b))
        assert ranks == ref[t], (t, ranks, ref[t])
        ps = [update(pp[j], anchors[j], ws[m], q, v)[0] for j, m in enumerate(RANK[:2])]
        replies = dict(zip(q, v))
        graph = old.update(graph, replies, g, "graph")
        freq = old.update(freq, replies, None, "frequency")
    start, length = {"stable": (0, 36), "switch": (scene["cut"], 18), "return": (scene["cut"] + 10, 10)}[
        scene["arm"]
    ]
    return [sum(z) for z in zip(*ref[start : start + length])]


def read_state(p, loc):
    raw = p.directions(loc).tolist()
    n = [4 * x + y for x, y in zip(raw[:30:2], raw[1:30:2])]
    z = [16 * x + 4 * y + t for x, y, t in zip(raw[30:75:3], raw[31:75:3], raw[32:75:3])]
    return n, decode(z), raw


def physical(s, arm, trace, w, event):
    seed = s["seed"]
    scene = world(seed)
    keys = scene["keys"]
    loc = [j for j in range(96) if j not in keys][:76]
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
            assert p.directions(loc).tolist() == digits(count(s["reports"][:4]), states[u]) + [
                hits[18][0] if n == 22 else 2
            ]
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
        n, mem, raw = read_state(p, loc)
        choice = pick(prices(mem), s["order"][t])
        if t == 18:
            assert choice == pending["query"]
        answers = [
            raw[-1] if k == 0 and t == 18 else s["reports"][t + 4][a] for k, a in enumerate(choice)
        ]
        new = digits(n, quant(update(mem, prior(n, w), w, choice, answers)[0])) + [2]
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
    r = json.loads((dest / "report.json").read_bytes())
    seeds = r["seeds"]
    n = len(seeds)
    assert (
        seeds in ([242999], list(range(243000, 243128)))
        and r["ranking_order"] == list(RANK)
        and r["columns"] == list(run.old.COLUMNS)
    )
    verify_training(dest, r)
    fit = json.loads(run.prev.base.FIT.read_bytes())["fit"]
    g = fit["graph"]["weights"]
    weights = r["weights"]
    models = json.loads((run.PRIOR / "results/report.json").read_bytes())["models"]
    logs = json.loads((dest / "core.json").read_bytes())
    rows = {}
    proof = {}
    prefix = {}
    with gzip.open(dest / "events.jsonl.gz", "rt") as stream:
        for arm in ARMS:
            for seed in seeds:
                run.guard()
                s, events, ranks = json.loads(next(stream))
                assert s == run.old.scene(seed, arm) and set(events) == set(METHODS)
                for m, event in events.items():
                    scores = replay(s, m, event, fit, models, weights)
                    rows.setdefault(arm + "/" + m, []).append(scores)
                    for ref, stop in [("stable", s["cut"]), ("switch", s["cut"] + 10)]:
                        point = (
                            event[0][: stop + 1],
                            event[1][:stop],
                            event[3][: stop + 1] if len(event) > 3 else None,
                        )
                        if arm == ref:
                            prefix[seed, m, ref] = point
                        elif ARMS.index(arm) > ARMS.index(ref) and m != "given":
                            assert point == prefix[seed, m, ref]
                rows.setdefault(arm + "/ranking", []).append(rank(s, events["random"], ranks, weights, g))
                if arm == "return" and seed == seeds[0]:
                    for m in ("core", "gate_table"):
                        proof[m] = physical(s, m, logs[m], weights["learn"], events["learn"])
                    for a, b in zip(logs["core"][3:], logs["gate_table"][3:]):
                        assert a["rules"] == b["rules"] and a["places"][:8] == b["places"][:8]
                        if a["step"] == "continue":
                            assert a["places"] == b["places"]
                    for name, history in logs.items():
                        # These two addresses receive their first lesson only at the last step.
                        proof[name]["before_lesson"] = history[-2]["places"][8:]
                        proof[name]["after_lesson"] = history[-1]["places"][8:]
                        proof[name]["unwritten_read_changes"] = sum(
                            z["places"][8:] != history[3]["places"][8:] for z in history[4:-1]
                        )
            print("verified", arm, n, flush=True)
        assert not stream.read()
    rows = {k: np.array(v) for k, v in rows.items()}
    totals = {k: v.sum(0).tolist() for k, v in rows.items()}
    assert totals == r["totals"]
    draws = np.random.default_rng(1183).integers(n, size=(5000, n))
    tests = {}

    def compare(d):
        return dict(
            diff=int(sum(d)),
            ci=np.percentile(d[draws].mean(1), [2.5, 97.5]).tolist(),
            wins=int((d < 0).sum()),
            ties=int((d == 0).sum()),
        )

    for arm in ARMS:
        for m in METHODS[1:]:
            tests[arm + "/" + m] = compare(rows[arm + "/learn"][:, 2] - rows[arm + "/" + m][:, 2])
        v = rows[arm + "/ranking"]
        for j, m in enumerate(RANK[1:], 1):
            tests[arm + "/ranking/" + m] = compare(v[:, 0] - v[:, j])
    assert tests == r["tests"]
    gates = {
        k: tests["switch/" + k]["ci"][1] < 0
        for k in ("graph", "fixed", "frequency", "ranking/graph", "ranking/fixed")
    }
    for key, i in [("false_accept", 0), ("miss", 1)]:
        gates[key] = totals["switch/learn"][i] <= totals["switch/graph"][i]
    for arm in ("stable", "return"):
        gates[arm] = totals[arm + "/learn"][2] <= totals[arm + "/graph"][2]
    assert gates == r["gates"] and r["eligible"] == (all(gates.values()) if n > 1 else None)
    ok = all(
        p["novel"] == p["retained"] == 32 and p["continued"] == 2 and p["resumed"] == 18
        for p in proof.values()
    )
    result = dict(
        core_pass=ok,
        adopt=bool(ok and r["eligible"]) if n > 1 else None,
        physical=proof,
        trajectories=n * 33,
        rank_steps_per_method=n * 3 * 36,
        scored_pairs_per_method=n * 64 * 96,
        training_steps=13824,
    )
    out = dest / "audit.json"
    if out.exists():
        assert json.loads(out.read_bytes()) == result
    else:
        run.save(out, result)
    print("audit", result)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    audit(Path(sys.argv[1]))
