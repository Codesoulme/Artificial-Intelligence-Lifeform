"""Resume direct online updates without access to the task generator."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'extend288_1429'))
from learner import public,select,indices,update


def continue_learning(req):
    assert set(req)=={'public','state','questions','x','y'}
    weights,vocab,bank = public(req['public'])
    names = req['state']['names']
    memory = np.asarray(req['state']['matrix'])
    assert len(req['questions'])==96
    for line,x,y in zip(req['questions'],req['x'],req['y'],strict=True):
        slots = np.array([indices(names[i],select(q,weights,vocab),False) for i,q in enumerate(line)])
        assert slots.shape==(16,4) and slots.min()>=0
        update(memory,bank,slots,np.asarray(x),np.asarray(y))
    return dict(names=names,matrix=memory.tolist())


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    for line in sys.stdin.buffer:
        print(json.dumps(continue_learning(json.loads(line)),allow_nan=False),flush=True)
