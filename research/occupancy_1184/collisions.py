"""Post hoc collision certificate for the unchanged write rule. Standard library only."""

import gzip
import json
import sys
from pathlib import Path


def check(folder, seed):
    def load(kind):
        with gzip.open(folder / f"{seed}-{kind}.json.gz", "rt", encoding="utf8") as f:
            return json.load(f)

    sweep = load("sweep")
    episode = load("life")
    assert sweep["seed"] == episode["course"]["seed"] == seed
    rows = sweep["results"]["forced"]["runs"]
    ambiguous = {}
    for y, row in enumerate(rows):
        assert row["label"] == y
        for k, (v, ok, raw) in enumerate(zip(row["rows"], row["written"], row["raw"], strict=True)):
            if ok and not any(v):
                assert k not in ambiguous and sweep["default"][k] == raw == y
                ambiguous[k] = y
    extra=[]
    for row in sweep['results']['reserved']['runs']:
        for k,(v,known,rounded) in enumerate(zip(row['rows'],row['known'],row['rounded'],strict=True)):
            if known and not rounded and ambiguous.get(k)!=row['label']:
                assert v==rows[row['label']]['rows'][k] and any(v) and not any(round(x,4) for x in v)
                extra.append(dict(key=k,label=row['label'],row=v,default=sweep['default'][k]))
    states = episode["traces"]
    keys = episode["course"]["keys"]

    def params(frame):
        body = frame["snapshot"]["body"]
        s = body["state"]
        return s["backbone"], s["gate"], s["places"]

    def flags(frame):
        return int.from_bytes(bytes.fromhex(frame["snapshot"]["body"]["occupancy"]), "little")

    forced, bitmap = states["forced"], states["bitmap"]
    assert len(forced) == len(bitmap) == 10
    # Same pre-proposal state, different knowledge of occupancy, different decisions.
    for i in (4, 7):
        assert params(forced[i]) == params(bitmap[i])
    differences = []
    for i in (5, 8):
        key = keys[8 if i == 5 else 9]
        x, y = forced[i]["action"], bitmap[i]["action"]
        assert x["key"] == y["key"] == key and x["candidate"] == y["candidate"] == sweep["default"][key]
        assert not x["ask"] and y["ask"] and x["prior"] == x["candidate"] and y["prior"] == -1
        assert not (flags(bitmap[i - 1]) >> key) & 1
        assert ((flags(bitmap[i]) >> key) & 1) == (i == 8)
        differences.append(
            dict(
                step=bitmap[i]["step"],
                address=key,
                default=x["prior"],
                votes=y["votes"],
                equal_parameters_after=params(forced[i]) == params(bitmap[i]),
            )
        )
    collisions = []
    for i in (2, 7, 8, 9):
        if params(bitmap[i - 1]) == params(bitmap[i]) and flags(bitmap[i - 1]) != flags(bitmap[i]):
            collisions.append(bitmap[i]["step"])
    return dict(
        ambiguous=[[k, v] for k, v in sorted(ambiguous.items())],
        bits_required=len(ambiguous), rounded_ordinary=extra,
        choices=differences,
        unchanged_parameters_changed_occupancy=collisions,
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    folder = Path(sys.argv[1])
    out = {}
    for seed in range(245000, 245004):
        if (folder / "STOP").exists() or (Path(__file__).parent / "STOP").exists():
            raise SystemExit("STOP")
        out[str(seed)] = check(folder, seed)
    result = folder / "collisions.json"
    if result.exists():
        assert json.loads(result.read_bytes()) == out
    else:
        with result.open("x", encoding="utf8", newline="\n") as f:
            json.dump(out, f, indent=2, sort_keys=True)
            f.write("\n")
    print("verified bits per backbone", [x["bits_required"] for x in out.values()])
