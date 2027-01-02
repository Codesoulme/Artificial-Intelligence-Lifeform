"""Read-only worker. Input consists of public parameters, texts, observations and snapshots."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("reader", Path(__file__).resolve().parents[1]/"stateonly_1420"/"learner.py")
reader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader)


def prepare(public, packet):
    assert set(public) == {"tokens","bank","weights"}
    assert set(packet) == {"questions","observations"}
    weights = np.array(public["weights"])
    vocab = {s:i+1 for i,s in enumerate(public["tokens"])}
    names = [[reader.select(q,weights,vocab) for q in line] for line in packet["questions"]]
    values = np.array(packet["observations"])
    assert values.shape == (2*len(names),16,8)
    return names,values,np.array(public["bank"])


def respond(snapshot, material):
    assert set(snapshot) == {"names","matrix"}
    names,values,bank = material
    tables = snapshot["names"]
    take = np.array([[reader.indices(tables[i],s,False) for i,s in enumerate(line)] for line in names])
    lookup = (bank@np.array(snapshot["matrix"])).argmax(-1).reshape(16,4,8)
    room,lamp,off,on = np.maximum(take,0).transpose(2,0,1)
    recovered = lookup[np.arange(16),room]
    t,i = np.indices(room.shape)
    result = []
    for x in np.split(values,2):
        bit = x[t,i,4+recovered[t,i,lamp+4]]
        pred = x[t,i,recovered[t,i,np.where(bit,on,off)]]
        pred[take.min(2)<0] = -1
        result.extend(pred.tolist())
    return result


def main():
    for line in sys.stdin.buffer:
        obj = json.loads(line)
        if set(obj)=={"public","packets"}:
            material = [prepare(obj["public"],v) for v in obj["packets"]]
            out = True
        else:
            assert set(obj)=={"state","count"} and obj["count"] in (1,2)
            out = [respond(obj["state"],v) for v in material[:obj["count"]]]
        print(json.dumps(out,separators=(",",":")),flush=True)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    main()
