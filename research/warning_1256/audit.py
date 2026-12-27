"""Recompute choices without the scoring module, using the original scores and labels."""
from collections import Counter
from itertools import product
from pathlib import Path
import gzip
import json
import sys

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes())


def rank(values):
    return sorted(range(4), key=lambda i: (-values[i], i))


def confidence(values):
    a,b = rank(values)[:2]
    return values[a]-values[b]


def audit(out):
    decisions = read(out/"decisions.json.gz")
    doc = read(out/"score.json")
    methods = ["joint","second","fourth","fixed","disagree","changed"]
    seen = set()
    truth = read(HERE.parent/"cross_1255/results/score.json")["damage"]
    for cell in ("aa","bb","ab","ba"):
        actual = set()
        source = {"aa":"successive_1250","bb":"shift_1254"}.get(cell,"cross_1255")
        mode = cell if source == "cross_1255" else "clear"
        counts = {m:Counter() for m in methods}
        event_counts = {m:Counter() for m in methods}
        for seed,cue in product([282000,283000],[34,35]):
            data = read(HERE.parent/source/"results"/f"{seed}-c{cue}-{mode}.json.gz")
            assert len(data["rows"]) == 24
            for n,episode in enumerate(data["rows"]):
                bank = {}
                last = None
                for t,event in enumerate(episode["steps"],1):
                    slot = event["item"]
                    bank[slot] = event["receipt"]
                    layer2,layer4 = zip(*event["read"]["score"][2:8])
                    merged = [[x+y for x,y in zip(a,b)] for a,b in zip(layer2,layer4)]
                    predictions = [rank(v)[0] for v in merged]
                    if t >= 7:
                        key = f"{cell}-{seed}-{cue}-{n:02}-{t}"
                        assert key not in seen
                        seen.add(key)
                        r = decisions[key]
                        eligible = sorted(set(range(6))-{slot})
                        assert r["slot"] == slot and r["before"] == last and r["after"] == predictions
                        assert set(r["alarms"]) == set(methods)
                        danger = {j for j in eligible if last[j] == bank[j] and predictions[j] != bank[j]}
                        recovery = {j for j in eligible if last[j] != bank[j] and predictions[j] == bank[j]}
                        assert sorted(danger) == r["damage"] and sorted(recovery) == r["recovered"]
                        for j in danger:
                            actual.add(f"{cell[0]}-{seed}-{cue}-{n:02}-{t}/{j}")
                        for m in methods:
                            if m == "fixed":
                                selected = [4 if slot == 5 else 5]
                            elif m == "disagree":
                                selected = [j for j in eligible if rank(prev2[j])[0] != rank(prev4[j])[0]]
                            elif m == "changed":
                                selected = [j for j in eligible if predictions[j] != last[j]]
                            else:
                                scores = {"second":prev2,"fourth":prev4,"joint":prevjoint}[m]
                                selected = [sorted((confidence(scores[j]),j) for j in eligible)[0][1]]
                            assert selected == r["alarms"][m]
                            event_counts[m][[["neither","alarmOnly"],["damageOnly","both"]][bool(danger)][bool(selected)]] += 1
                            for j in eligible:
                                counts[m][[["tn","fp"],["fn","tp"]][j in danger][j in selected]] += 1
                                counts[m]["recovered"] += int(j in recovery and j in selected)
                    prev2,prev4,prevjoint,last = layer2,layer4,merged,predictions
        assert sorted(actual) == truth[cell]
        for method in methods:
            result = doc["cells"][cell][method].copy()
            assert Counter(result.pop("steps")) == event_counts[method]
            assert Counter(result) == counts[method]
            assert sum(result[k] for k in ("tp","fp","fn","tn")) == 1440
    assert len(seen) == 1152 and seen == set(decisions)
    cells = doc["cells"]
    assert doc["candidate"] == all(cells[c]["joint"]["tp"] > max(7,cells[c]["fixed"]["tp"]) for c in ("aa","ba"))
    assert doc["conditional"] == (all(cells[c]["changed"]["tp"] == 11 for c in ("aa","ba"))
                                  and sum(cells[c]["changed"]["fp"] for c in ("aa","ba")) < 22
                                  and cells["ab"]["changed"]["fp"] == cells["bb"]["changed"]["fp"] == 0)
    print("Confirmed 34560 decisions and all 22 original damage locations.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/"results")
