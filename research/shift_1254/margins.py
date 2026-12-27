"""Post-hoc descriptive score gaps for matched, correctly predicted decisions."""
import gzip
import json
import statistics
from pathlib import Path


def gap(scores, gold):
    assert len(scores) == 4 and gold == scores.index(max(scores))
    return scores[gold] - max(s for i, s in enumerate(scores) if i != gold)


def summarize(root):
    decisions = json.loads(gzip.decompress((root / "decisions.json.gz").read_bytes()))
    records = {k: {} for k in ("current", "prior", "target")}
    for path in sorted(root.glob("*-c*-*.json.gz")):
        doc = json.loads(gzip.decompress(path.read_bytes()))
        for n, case in enumerate(doc["rows"]):
            for step, event in enumerate(case["steps"][6:], 7):
                name = f"{doc['seed']}-{doc['first']}-{n:02}-{step}"
                row = decisions[name]
                view = event["read"]
                arm = doc["mode"]
                assert view["state"] == row["arms"][arm]["state"]
                for i, gold in enumerate(row["labels"]):
                    values = [statistics.mean(pair) for pair in zip(*view["score"][i+2], strict=True)]
                    delta = gap(values, gold)
                    key = "current" if i == row["slot"] else "prior"
                    if key == "current":
                        assert delta == row["arms"][arm]["margin"]
                    records[key].setdefault((name, i), {})[arm] = delta
                for side, table in enumerate(row["table"]):
                    delta = gap(view["rank"][side], table["gold"])
                    records["target"].setdefault((name, side), {})[arm] = delta
    out = {}
    for key, data in records.items():
        pairs = [(r["clear"], r["shield"]) for r in data.values()]
        assert len(pairs) == {"current": 288, "prior": 1440, "target": 576}[key]
        a, b = zip(*pairs)
        out[key] = dict(n=len(pairs), minimum=[min(a), min(b)],
                        median=[statistics.median(a), statistics.median(b)],
                        larger=sum(x < y for x, y in pairs), smaller=sum(x > y for x, y in pairs),
                        equal=sum(x == y for x, y in pairs))
    return out


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    root = Path(__file__).resolve().parent / "results"
    result = summarize(root)
    assert result == json.loads((root / "margins.json").read_bytes())
    print(result)
