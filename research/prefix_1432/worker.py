"""Six separate states. Only the frozen text parse is shared."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'extend288_1429'))
from learner import public, indices, select, update


def choose(names, x, tables, memory, bank, entropy):
    slots = np.array([[indices(tables[i],s,False) for i,s in enumerate(row)] for row in names])
    unknown = slots.min(2)<0
    if not entropy:
        return unknown.argmax(0)
    room,lamp,off,on = np.maximum(slots,0).transpose(2,0,1)
    locations = room[:,:,None]*8+np.stack([off,on,4+lamp],2)
    raw = bank[locations]@memory
    exp = np.exp(raw-raw.max(3,keepdims=True))
    p = exp/exp.sum(3,keepdims=True)
    by_value = p[:,:,:2]@np.eye(4)[x[:,:,:4]]
    bit = x[:,:,4:,None]
    mix = (1-bit)*by_value[:,:,0:1]+bit*by_value[:,:,1:2]
    dist = (p[:,:,2:3]@mix).squeeze(2)
    score = -(dist*np.log(dist+1.e-12)).sum(2)
    return np.where(unknown,np.log(4.),score).argmax(0)


def run():
    w,vocab,bank = public(json.loads(sys.stdin.buffer.readline()))
    states = [([[[],[],[]] for _ in range(16)],np.zeros((16,32,4))) for _ in range(6)]
    for t,line in enumerate(sys.stdin.buffer,1):
        texts,obs = json.loads(line)
        x = np.array(obs)
        assert x.shape==(8,16,8)
        names = [[select(q,w,vocab) for q in row] for row in texts]
        choices = [choose(names,x,tab,m,bank,j<3) for j,(tab,m) in enumerate(states)]
        print(json.dumps(np.asarray(choices).tolist()),flush=True)
        feedback = np.array(json.loads(sys.stdin.buffer.readline()))
        assert feedback.shape==(6,16) and ((feedback>=0)&(feedback<4)).all()
        for (tab,m),pick,y in zip(states,choices,feedback,strict=True):
            slots = np.array([indices(tab[i],names[k][i],True) for i,k in enumerate(pick)])
            update(m,bank,slots,x[pick,np.arange(16)],y)
        if t%96==0:
            print(json.dumps([dict(names=tab,matrix=m.tolist()) for tab,m in states],allow_nan=False),flush=True)
    assert t==288


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    run()
