"""Verify writes, state history, decisions and counters against the saved synthetic course."""

import sys, json
from pathlib import Path
import run1184 as run
import numpy as np
from journey import world, encode, digest, public_seed, Backbone
from reader import Reader, MODES


def inspect_sweep(data, b):
    assert b.signature == data["backbone"] and set(data["results"]) == set(MODES)
    base = b.b
    assert np.array_equal(base.argmax(1), data["default"])
    out = {}
    for mode in MODES:
        run.guard()
        z = data["results"][mode]
        is_table = mode == "table"
        assert z["blank"] == (data["default"] if mode == "forced" else [-1] * 96)
        assert len(z["runs"]) == 4
        dropped = wrong = miss = drift = reject = zeros = changed = lost = rounded_drop = margin_bad = 0
        low = None
        peak = 0.0
        for y, row in enumerate(z["runs"]):
            assert y == row["label"] and all(
                len(row[k]) == 96 for k in ("known", "rounded", "written", "raw", "rows", "stable")
            )
            if not is_table:
                values = np.array(row["rows"])
                norms = np.linalg.norm(values, axis=1)
                raw = np.array(data["results"]["forced"]["runs"][y]["rows"])
                if mode in ("zero", "bitmap"):
                    assert np.array_equal(raw, values)
                if mode == "reserved":
                    keep = (raw != 0).any(1)
                    assert np.array_equal(raw[keep], values[keep])
                    changed += int((~keep).sum())
                for k in range(96):
                    target = [j for j in range(4) if j != y]
                    v = values[k]
                    a = b.readout[:, y, None] - b.readout[:, target]
                    margins = base[k, y] - base[k, target] + np.linalg.norm(b.x[k]) * (v @ a)
                    assert abs(float(margins.min()) - row["margin"][k]) < 1e-9
                    if not row["written"][k]:
                        continue
                    assert norms[k] <= 3.6
                    allow_zero = bool(min(base[k, y] - base[k, target]) >= 0.05)
                    assert allow_zero == bool(not np.any(raw[k]))
                    if mode == "reserved" and allow_zero:
                        assert abs(norms[k] - 1.0e-5) < 1e-11 and min(v @ a) > 0
                    assert row["known"][k] == (mode in ("bitmap", "forced") or bool(np.any(v)))
                    assert row["rounded"][k] == (
                        mode in ("bitmap", "forced") or bool(np.any(np.round(v, 4)))
                    )
                    low = min(low if low is not None else 1e9, float(margins.min()))
                    peak = max(peak, float(norms[k]))
                    margin_bad += int(min(margins) < 0.05 - 1e-5)
                    zeros += int(not np.any(v))
            else:
                assert row["rows"] == row["raw"] == [y] * 96 and row["margin"] is None
            for k, (ok, known, ans, stress, repeat) in enumerate(
                zip(*(row[key] for key in ("written", "known", "raw", "rounded", "stable")))
            ):
                reject += int(not ok)
                miss += int(ok and not known)
                wrong += int(ok and known and ans != y)
                drift += int(not repeat)
                dropped += int(ans != y and ok)
                lost += int(ok and known and not stress)
                rounded_drop += int(ok and not stress)
        stress = z["boundary"]
        if stress:
            assert stress["load"] < 3.6
            v = z["runs"][stress["label"]]["rows"][stress["key"]]
            assert stress["load"] ** 2 - 1e-10 + sum(x * x for x in v) > 3.6**2
        out[mode] = dict(
            blank_false=sum(x != -1 for x in z["blank"]),
            rejected=reject,
            miss=miss,
            wrong=wrong,
            raw_wrong=dropped,
            repeat_drift=drift,
            zero_rows=zeros,
            marked=changed,
            rounded_new_miss=lost,
            rounded_total_miss=rounded_drop,
            margin_bad=margin_bad,
            min_margin=low,
            max_norm=peak,
            atomic=(
                None
                if not stress
                else (
                    not stress["accepted"] and stress["unchanged"] and stress["before"] == stress["after"]
                )
            ),
        )
    return out


def check_life(seed, b, data, proof):
    env = world(seed)
    c = data["course"]
    keys = env["keys"]
    assert c == run.curriculum(seed, b) and c["keys"] == keys
    assert set(data["traces"]) == set(proof["proof"]) == set(MODES) and seed == proof["seed"]
    assert c["labels"] == [(v + i % 2) % 4 for i, v in enumerate(c["default"][:8])]
    assert [sum(p[2]) for p in c["prompts"]] == [1, 1, 2, 2]
    assert [p[0] for p in c["prompts"]] == [keys[0], keys[8], keys[0], keys[9]]
    assert [p[1] for p in c["prompts"]] == [
        (c["labels"][0] + 1) % 4,
        c["default"][8],
        (c["labels"][0] + 2) % 4,
        c["default"][9],
    ]
    assert c["final"] == (c["default"][8] + 1) % 4
    out = {}
    for m, trace in data["traces"].items():
        run.guard()
        assert [row["step"] for row in trace] == list(run.STEPS)
        p = proof["proof"][m]
        assert p["restored"] == trace[6]["snapshot"]["sha256"]
        assert len(p["full"]) == len(p["log_free"]) == 96
        assert [p["full"][k] for k in keys] == trace[6]["places"]
        taught = {}
        previous = None
        actions = []
        unknown = miss = wrong = 0
        novel = []
        peak = 0.0
        matrix = None
        first_changed = 0
        untouched_damage = 0
        for i, row in enumerate(trace):
            snap = row["snapshot"]
            body = snap["body"]
            state = body["state"]
            assert digest(body) == snap["sha256"]
            assert state["seed"] == seed and state["backbone"] == (None if m == "table" else b.signature)
            assert body["mode"] == m
            reader = Reader.restore(snap, m, seed, b)
            mat = reader.person.places
            action = row["action"]
            edits = []
            if i in (2, 3, 9):
                edits = (
                    list(zip(keys[:8], c["labels"]))
                    if i == 2
                    else [(keys[0], c["labels"][0])] if i == 3 else [(keys[8], c["final"])]
                )
                if not action["accepted"]:
                    edits = []
            if 4 <= i <= 8:
                j = {4: 0, 5: 1, 6: 2, 7: 2, 8: 3}[i]
                k, y, replies = c["prompts"][j]
                old = previous[keys.index(k)]
                ask = old != y
                assert (
                    action["key"] == k
                    and action["candidate"] == y
                    and action["prior"] == old
                    and action["ask"] == ask
                )
                assert action["votes"] == (replies[:1] if i == 6 and ask else replies if ask else [])
                if action["accepted"]:
                    assert i != 6 and sum(action["votes"]) >= 2
                    edits = [(k, y)]
                if i != 6:
                    actions.append(action)
            if i == 2:
                first_changed = sum(x != v for x, v in zip(previous[:8], c["labels"]))
            taught.update(edits)
            if matrix is not None:
                change = matrix != mat
                change = change.any(1) if change.ndim > 1 else change
                assert set(np.flatnonzero(change)) <= set(k for k, _ in edits)
            matrix = mat.copy()
            if m != "table":
                peak = max(peak, float(np.linalg.norm(mat.astype(float))))
                assert peak <= 3.6
            if m == "bitmap":
                assert int.from_bytes(bytes.fromhex(body["occupancy"]), "little") == sum(
                    1 << k for k in taught
                )
            else:
                assert body["occupancy"] is None
            if i:
                assert state["gate"] == trace[1]["snapshot"]["body"]["state"]["gate"]
            assert row["rules"] == reader.person.transitions([x[:3] for x in env["novel"]]).tolist()
            novel.append(sum(x == y[3] for x, y in zip(row["rules"], env["novel"])))
            if m == "table":
                decoded = mat.tolist()
            else:
                scores = b.b + np.linalg.norm(b.x, axis=1)[:, None] * (mat.astype(float) @ b.readout)
                decoded = scores.argmax(1).tolist()
                for k in run.KEYS:
                    if (m == "bitmap" and k not in taught) or (
                        m in ("zero", "reserved") and not np.any(mat[k])
                    ):
                        decoded[k] = -1
            assert [decoded[k] for k in keys] == row["places"]
            if i == 6:
                assert decoded == p["full"]
            for key, v in zip(keys, row["places"]):
                if key not in taught:
                    unknown += int(v != -1)
                else:
                    miss += int(v == -1)
                    wrong += int(v != -1 and v != taught[key])
            if i > 2:
                untouched_damage += sum(a != b for a, b in zip(previous[1:8], row["places"][1:8]))
            previous = row["places"]
        correct = c["labels"].copy()
        correct[0] = c["prompts"][2][1]
        correct.extend([c["final"], c["default"][9]])
        false_retained = sum(
            trace[i]["places"][k] == c["prompts"][j][1] for i, k, j in ((4, 0, 0), (5, 8, 1))
        )
        known_false = sum(x["accepted"] for x in actions[:2])
        missed = sum(not x["accepted"] for x in actions[2:])
        final = sum(a == b for a, b in zip(previous, correct))
        resumed = p["identical"] and p["resumed"] == [t["snapshot"]["sha256"] for t in trace[7:]]
        out[m] = dict(
            unknown_answers=unknown,
            known_refusals=miss,
            known_wrong=wrong,
            wrong_retained=false_retained,
            false_write=known_false,
            missed_truth=missed,
            queries=sum(len(x["votes"]) for x in actions),
            answers_final=final,
            continued=previous[8] == c["final"] and trace[9]["action"]["accepted"],
            no_log=p["full"] == p["log_free"],
            resumed=resumed,
            novel=novel[1],
            retained=min(novel[2:]),
            untouched_damage=untouched_damage,
            repeat_same=trace[2]["places"] == trace[3]["places"],
            taught=sum(trace[2]["places"][j] == c["labels"][j] for j in range(8)),
            changed=first_changed,
            peak_norm=peak,
            personal=mat.nbytes + reader.person.gate.nbytes + (12 if m == "bitmap" else 0),
            snapshot=len(encode(trace[6])),
        )
    return out


def check(dest, seed):
    b = Backbone(public_seed(seed))
    read = lambda stage: run.load(dest / f"{seed}-{stage}.json.gz")
    sw = inspect_sweep(read("sweep"), b)
    life = check_life(seed, b, read("life"), read("resume"))
    passing = {}
    for m in MODES:
        x, y = sw[m], life[m]
        passing[m] = bool(
            not any(
                x[k]
                for k in (
                    "blank_false",
                    "rejected",
                    "miss",
                    "wrong",
                    "raw_wrong",
                    "repeat_drift",
                    "margin_bad",
                )
            )
            and x["atomic"] is not False
            and not any(
                y[k]
                for k in (
                    "unknown_answers",
                    "known_refusals",
                    "known_wrong",
                    "wrong_retained",
                    "false_write",
                    "missed_truth",
                    "untouched_damage",
                )
            )
            and all(y[k] for k in ("continued", "no_log", "resumed", "repeat_same"))
            and y["answers_final"] == 10
            and y["taught"] == 8
            and y["novel"] == y["retained"] == 32
        )
    result = dict(
        seed=seed,
        passed=passing,
        sweep=sw,
        life=life,
        shared=b.size + b.index_size,
        sources=run.sources(),
        python=sys.version.split()[0],
        numpy=np.__version__,
    )
    run.save(dest / f"{seed}-audit.json", result)
    print("checked", seed, passing, flush=True)
