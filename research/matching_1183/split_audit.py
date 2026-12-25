"""Run the same audit as separate bounded stages, with input fingerprints on every stage."""

import hashlib, json, sys, gzip
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit import ARMS, METHODS, RANK, physical, rank, replay, verify_training
import run1183 as run
import numpy as np


def split(dest, stage, work):
    work.mkdir(exist_ok=True)
    digest = hashlib.sha256()
    for path in [
        dest / name for name in ("training.json.gz", "core.json", "report.json", "events.jsonl.gz")
    ] + [
        Path(__file__),
        Path(__file__).with_name("audit.py"),
        Path(run.__file__),
        run.prev.base.FIT,
        run.PRIOR / "results/report.json",
    ]:
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    fingerprint = digest.hexdigest()

    def store(payload):
        run.save(work / (stage + ".json"), [fingerprint, payload])

    def load(key):
        sha, data = json.loads((work / (key + ".json")).read_bytes())
        assert sha == fingerprint
        return data

    r = json.loads((dest / "report.json").read_bytes())
    seeds = r["seeds"]
    n = len(seeds)
    assert (
        seeds in ([242999], list(range(243000, 243128)))
        and r["ranking_order"] == list(RANK)
        and r["columns"] == list(run.old.COLUMNS)
    )
    if stage == "training":
        verify_training(dest, r)
        store(True)
        return
    fit = json.loads(run.prev.base.FIT.read_bytes())["fit"]
    g = fit["graph"]["weights"]
    weights = r["weights"]
    models = json.loads((run.PRIOR / "results/report.json").read_bytes())["models"]
    logs = json.loads((dest / "core.json").read_bytes())
    rows = {}
    proof = {}
    prefix = {}
    if stage == "physical":
        with gzip.open(dest / "events.jsonl.gz", "rt") as stream:
            for line in stream:
                s, events, _ = json.loads(line)
                arm, seed = s["arm"], s["seed"]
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
                    assert s == run.old.scene(seeds[0], "return")
                    store(proof)
                    return
        raise ValueError("missing entity")
    if stage == "combine":
        assert load("training") is True
        proof = load("physical")
        assert set(proof) == {"core", "gate_table"}
        for i in range(4):
            part = load("batch" + str(i))
            assert set(part) == {arm + "/" + m for arm in ARMS for m in (*METHODS, "ranking")}
            for k, v in part.items():
                rows.setdefault(k, []).extend(v)
        assert all(len(v) == n for v in rows.values())
        return combine(dest, n, r, rows, proof)
    batch = int(stage[-1])
    assert stage == "batch" + str(batch) and batch in range(4)
    with gzip.open(dest / "events.jsonl.gz", "rt") as stream:
        for arm in ARMS:
            for seed in seeds:
                run.guard()
                s, events, ranks = json.loads(next(stream))
                if not batch * n // 4 <= seeds.index(seed) < (batch + 1) * n // 4:
                    continue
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
        assert not stream.read()
    store(rows)


def combine(dest, n, r, rows, proof):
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
    split(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
