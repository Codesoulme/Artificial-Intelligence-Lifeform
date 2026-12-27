"""Secondary paired diagnostics. No scores or gold labels enter alternate()."""
import gzip
import json
from pathlib import Path
import sys
from collections import Counter

HERE = Path(__file__).resolve().parent


def alternate(predictions, enabled):
    if not enabled:
        return None
    missing = set(range(4)).difference(predictions)
    assert len(missing) == 1 and len(predictions) == 3
    return missing.pop()


def analyze(rows, scores):
    assert len(rows) == 864
    outputs = {}
    for arm in ("clear", "shield"):
        phases = {key: Counter() for key in ("teach", "amend")}
        groups = {key: Counter() for key in ("changed", "stable")}
        records = {}
        for name, row in sorted(rows.items()):
            key, number = name.rsplit("-", 1)
            step = int(number)
            trial = row["arms"][arm]
            phase = phases["amend" if step > 6 else "teach"]
            for side, target in enumerate(trial["targets"]):
                idx = 3 * side
                predictions = trial["protected"][idx:idx+3]
                native = target["answer"]
                candidate = alternate(predictions, native is not None)
                # Equivalent arithmetic check uses only the already decoded inputs.
                assert candidate == (6 - sum(predictions) if target["distinct"] and target["covered"] else None)
                truth = row["table"][side]["gold"]
                hit, alt_hit = native == truth, candidate == truth
                phase.update(n=1, native=int(hit), alternative=int(alt_hit),
                             fixed=int(alt_hit and not hit), lost=int(hit and not alt_hit))
                rec = dict(native=native, complement=candidate, gold=truth, raw=target["raw"],
                           inputs=predictions, step=step)
                if step >= 8:
                    previous = records[f"{key}-{step-1}/{side}"]
                    changed = truth != previous["gold"]
                    assert changed == (row["slot"] // 3 == side)
                    assert truth is not None and previous["gold"] is not None
                    group = "changed" if changed else "stable"
                    prior_hit = previous["native"] == previous["gold"]
                    outcome = ("right" if prior_hit else "wrong") + ("Right" if hit else "Wrong")
                    raw_switch = previous["raw"] != target["raw"]
                    rec.update(group=group, transition=outcome, rawSwitch=raw_switch)
                    groups[group].update([outcome])
                    groups[group].update(n=1, rawSwitch=int(raw_switch),
                                         stale=int(changed and native == previous["gold"]))
                records[f"{name}/{side}"] = rec
        assert len(records) == 1728
        for key, c in phases.items():
            ref = scores["cells"][key][arm]
            assert c["native"] == c["n"] - ref["completeErr"] - ref["earlyErr"] - ref["conflictErr"]
            assert c["native"] + c["fixed"] - c["lost"] == c["alternative"]
            selected = [v for v in records.values() if (v["step"] <= 6) == (key == "teach")]
            errors = {m: {j for j, v in enumerate(selected) if v[m] != v["gold"]} for m in ("native", "complement")}
            assert c["fixed"] == len(errors["native"] - errors["complement"])
            assert c["lost"] == len(errors["complement"] - errors["native"])
        for key, c in groups.items():
            assert c["n"] == 192 == sum(c[k] for k in ("rightRight","rightWrong","wrongRight","wrongWrong"))
            ref = scores["cells"]["amend"][arm]
            assert c["rightWrong"] + c["wrongWrong"] == ref["changedErr" if key == "changed" else "otherErr"]
        outputs[arm] = dict(phases=phases, changes=groups, records=records)
    return outputs


def main(root, dest=None):
    rows = json.loads(gzip.decompress((root / "decisions.json.gz").read_bytes()))
    scores = json.loads((root / "score.json").read_bytes())
    out = analyze(rows, scores)
    packed = gzip.compress(json.dumps(out, sort_keys=True).encode(), mtime=0)
    if dest is None:
        assert packed == (root / "diagnostic.json.gz").read_bytes()
    else:
        dest.mkdir(exist_ok=True)
        with (dest / "diagnostic.json.gz").open("xb") as f:
            f.write(packed)
    print({tag: (v["phases"], v["changes"]) for tag,v in out.items()})


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    if len(sys.argv) == 1:
        main(HERE / "results")
    else:
        main(Path(sys.argv[2]), Path(sys.argv[1]))
