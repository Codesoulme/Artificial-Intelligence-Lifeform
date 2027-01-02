"""One continuation policy per process. No world data or unchosen labels."""
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'extend288_1429'))
from learner import public, indices, update


def predict(keys,memory,x):
    raw = keys@memory
    probs = np.exp(raw-raw.max(axis=-1,keepdims=True))
    probs /= probs.sum(axis=-1,keepdims=True)
    pans = probs[:,:,:2]@np.eye(4)[x[:,:,:4]]
    bit = x[:,:,4:,None]
    branches = (1-bit)*pans[:,:,0:1]+bit*pans[:,:,1:2]
    return (probs[:,:,2:3]@branches).squeeze(2)


def select(policy,slots,x,bank,old,live):
    if policy=='first':
        return np.zeros(16,dtype=int)
    room,lamp,off,on = slots.transpose(2,0,1)
    keys = bank[8*room[:,:,None]+np.stack((off,on,4+lamp),axis=2)]
    now = predict(keys,live,x)
    ent = np.rint(-(now*np.log(now+1.e-12)).sum(2)*1.e9)
    if policy=='entropy':
        return ent.argmax(0)
    before = predict(keys,old,x)
    distance = np.rint(np.abs(now-before).sum(2)*.5e9)
    return np.where(distance==distance.max(0),ent,-np.inf).argmax(0)


def run(policy,stream):
    assert policy in ('first','entropy','diverge')
    _,_,bank = public(json.loads(next(stream)))
    lanes = np.arange(16)
    for line in stream:
        state = json.loads(line)
        assert set(state)=={'names','matrix'}
        old = np.asarray(state['matrix'])
        live = old.copy()
        for _ in range(96):
            named,obs = json.loads(next(stream))
            x = np.asarray(obs)
            slots = np.array([[indices(state['names'][i],s,False) for i,s in enumerate(row)] for row in named])
            assert slots.shape==(8,16,4) and slots.min()>=0 and x.shape==(8,16,8)
            pick = select(policy,slots,x,bank,old,live)
            print(json.dumps(pick.tolist()),flush=True)
            y = np.asarray(json.loads(next(stream)))
            assert y.shape==(16,) and y.min()>=0 and y.max()<4
            update(live,bank,slots[pick,lanes],x[pick,lanes],y)
        print(json.dumps(live.tolist(),allow_nan=False),flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    run(sys.argv[1],iter(sys.stdin.buffer))
