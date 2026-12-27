"""T1256. Prior-only signals and a separate post-write change detector."""
from pathlib import Path
import gzip
import hashlib
import json
import sys
import time

HERE = Path(__file__).resolve().parent
CELLS = dict(aa="successive_1250", ab="cross_1255", ba="cross_1255", bb="shift_1254")
METHODS = ("joint", "second", "fourth", "fixed", "disagree", "changed")


def read(path):
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)


def load(folder, name):
    folder = HERE.parent / folder / "results"
    path = folder / name
    assert hashlib.sha256(path.read_bytes()).hexdigest() == read(folder / "records.json")[name]
    return read(path)


def winner(x):
    return x.index(max(x))


def combine(layers):
    return [(a+b)/2 for a,b in zip(*layers, strict=True)]


def gap(values):
    a,b,*_ = sorted(values, reverse=True)
    return a-b


def warn(before, current):
    eligible = [i for i in range(6) if i != current]
    assert len(eligible) == 5
    choices = {"fixed": [max(eligible)], "disagree": [
        i for i in eligible if winner(before[i][0]) != winner(before[i][1])]}
    for mode, idx in [("joint", None), ("second", 0), ("fourth", 1)]:
        def key(i):
            return gap(combine(before[i]) if idx is None else before[i][idx])
        choices[mode] = [min(eligible, key=key)]
    return choices


def replay():
    signals = {}
    for cell, folder in CELLS.items():
        mode = "clear" if cell[0] == cell[1] else cell
        for seed in (282000, 283000):
            for cue in (34, 35):
                raw = load(folder, f"{seed}-c{cue}-{mode}.json.gz")
                for n,case in enumerate(raw["rows"]):
                    for step in (7,8,9):
                        name = f"{cell}-{seed}-{cue}-{n:02}-{step}"
                        event = case["steps"][step-1]
                        before = case["steps"][step-2]["read"]["score"][2:8]
                        slot = event["item"]
                        alarms = warn(before, slot)
                        after = event["read"]["score"][2:8]
                        left, right = ([winner(combine(v)) for v in scores] for scores in (before, after))
                        alarms["changed"] = [i for i in range(6) if i != slot and left[i] != right[i]]
                        signals[name] = dict(slot=slot, alarms=alarms, before=left, after=right)
    assert len(signals) == 1152
    # Only score once all prediction and change sets have been built.
    reference = load("cross_1255", "decisions.json.gz")
    summary = load("cross_1255", "score.json")
    damaged = {k: [] for k in CELLS}
    for name, row in signals.items():
        cell, suffix = name.split("-", 1)
        key = cell[0] + "-" + suffix
        now = reference[key]
        prev = reference[key[:-1] + str(int(key[-1])-1)]
        assert row["slot"] == now["slot"]
        assert row["before"] == prev["arms"][cell]["protected"][:6]
        assert row["after"] == now["arms"][cell]["protected"][:6]
        row.update(damage=[], recovered=[])
        for i, y in enumerate(now["labels"]):
            if i == row["slot"]:
                continue
            assert y == prev["labels"][i]
            if row["before"][i] == y != row["after"][i]:
                row["damage"].append(i)
                damaged[cell].append(f"{key}/{i}")
            if row["before"][i] != y == row["after"][i]:
                row["recovered"].append(i)
    assert damaged == summary["damage"]
    return signals


def score(rows):
    cells = {}
    for cell in CELLS:
        cases = [r for key,r in rows.items() if key.startswith(cell+"-")]
        assert len(cases) == 288
        cells[cell] = {}
        for method in METHODS:
            tp = fp = fn = tn = repaired = 0
            steps = dict(both=0, alarmOnly=0, damageOnly=0, neither=0)
            for r in cases:
                actual, alarm = set(r["damage"]), set(r["alarms"][method])
                tp += len(actual & alarm)
                fp += len(alarm - actual)
                fn += len(actual - alarm)
                tn += 5 - len(actual | alarm)
                repaired += len(alarm.intersection(r["recovered"]))
                key = ("both" if actual else "alarmOnly") if alarm else ("damageOnly" if actual else "neither")
                steps[key] += 1
            cells[cell][method] = dict(tp=tp,fp=fp,fn=fn,tn=tn,recovered=repaired,steps=steps)
    candidate = all(cells[k]["joint"]["tp"] >= 8 and
                    cells[k]["joint"]["tp"] > cells[k]["fixed"]["tp"] for k in ("aa","ba"))
    post = [cells[k]["changed"] for k in CELLS]
    conditional = (not any(x["fn"] for x in post)
                   and sum(x["fp"] for x in post) < sum(x["tp"] for x in post)
                   and not any(cells[k]["changed"]["fp"] for k in ("ab","bb")))
    return dict(cells=cells, candidate=candidate, conditional=conditional)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    start = time.perf_counter_ns()
    rows = replay()
    doc = score(rows)
    elapsed = time.perf_counter_ns() - start
    if len(sys.argv) == 1:
        out = HERE / "results"
        assert rows == read(out / "decisions.json.gz") and doc == read(out / "score.json")
        for k,digest in read(out / "records.json").items():
            assert hashlib.sha256((out/k).read_bytes()).hexdigest() == digest
    else:
        out = Path(sys.argv[1])
        out.mkdir(exist_ok=True)
        for file, obj in [("decisions.json.gz",rows), ("score.json",doc), ("timing.json",dict(ns=elapsed))]:
            data = (json.dumps(obj,sort_keys=True,indent=2)+"\n").encode()
            with (out/file).open("xb") as stream:
                stream.write(gzip.compress(data,mtime=0) if file.endswith(".gz") else data)
    print("Verified 5760 positions",doc["candidate"],doc["conditional"])
