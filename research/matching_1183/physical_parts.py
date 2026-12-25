"""Optional bounded restart audit. Check all 42 snapshots in three blocks, then resume continuously."""

from pathlib import Path
import sys, hashlib, gzip, json
import split_audit
from audit import (
    Person,
    Backbone,
    public_seed,
    world,
    record,
    encode,
    prices,
    read_state,
    pick,
    digits,
    quant,
    update,
    prior,
    count,
)
import run1183 as run
import numpy as np


def physical(s, arm, trace, w, event, block, stats):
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
    if block == "resume":
        assert [s["block"] for s in stats] == [0, 1, 2]
        writes = sum(s["writes"] for s in stats)
        peak = max(s["peak"] for s in stats)
        start = end = 0
    else:
        start = block * 14
        end = start + 14
    for n, row in enumerate(trace[:end]):
        p = Person.restore(row["state"], row["sha256"], arm, seed, base)
        if n >= start:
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
            if n >= start:
                assert p.directions(loc).tolist() == digits(count(s["reports"][:4]), states[u]) + [
                    hits[18][0] if n == 22 else 2
                ]
            if arm == "core" and n >= start:
                delta = set(np.flatnonzero((p.places != previous).any(1)))
                assert delta <= allowed
                writes += len(delta)
                peak = max(peak, float(np.linalg.norm(p.places.astype(float))))
        previous = p.places
    if block != "resume":
        return dict(block=block, writes=writes, peak=peak)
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


def execute(dest, stage, work):
    work.mkdir(exist_ok=True)
    digest = hashlib.sha256()
    for path in [
        dest / name for name in ("training.json.gz", "core.json", "report.json", "events.jsonl.gz")
    ] + [
        Path(split_audit.__file__),
        Path(__file__).with_name("audit.py"),
        Path(run.__file__),
        run.prev.base.FIT,
        run.PRIOR / "results/report.json",
    ]:
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    fingerprint = digest.hexdigest()

    stamp = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    r = json.loads((dest / "report.json").read_bytes())
    seed = r["seeds"][0]
    logs = json.loads((dest / "core.json").read_bytes())
    proof = {}
    with gzip.open(dest / "events.jsonl.gz", "rt") as stream:
        for line in stream:
            s, events, _ = json.loads(line)
            if s["arm"] == "return" and s["seed"] == seed:
                break
        else:
            raise ValueError("missing entity")
    assert s == run.old.scene(seed, "return")
    if stage == "resume":
        parts = []
        for i in range(3):
            sha, script, part = json.loads((work / f"snap{i}.json").read_bytes())
            assert sha == fingerprint and stamp == script
            parts.append(part)
        for m in ("core", "gate_table"):
            proof[m] = physical(
                s,
                m,
                logs[m],
                r["weights"]["learn"],
                events["learn"],
                "resume",
                [part[m] for part in parts],
            )
        for a, b in zip(logs["core"][3:], logs["gate_table"][3:]):
            assert a["rules"] == b["rules"] and a["places"][:8] == b["places"][:8]
            if a["step"] == "continue":
                assert a["places"] == b["places"]
        for name, history in logs.items():
            proof[name]["before_lesson"] = history[-2]["places"][8:]
            proof[name]["after_lesson"] = history[-1]["places"][8:]
            proof[name]["unwritten_read_changes"] = sum(
                z["places"][8:] != history[3]["places"][8:] for z in history[4:-1]
            )
        run.save(work / "physical.json", [fingerprint, proof])
    else:
        assert stage in ("snap0", "snap1", "snap2")
        for m in ("core", "gate_table"):
            proof[m] = physical(
                s, m, logs[m], r["weights"]["learn"], events["learn"], int(stage[-1]), None
            )
        run.save(work / (stage + ".json"), [fingerprint, stamp, proof])


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    execute(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
