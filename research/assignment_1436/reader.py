"""Read out fixed snapshots under independent and bijective decoding."""
import itertools
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from blindread_1430.reader import prepare,reader

PERMS = np.array(list(itertools.permutations(range(4))))


def decode(scores):
    best = scores[...,np.arange(4),PERMS].sum(-1).argmax(-1)
    return PERMS[best]


def respond(request,material):
    assert set(request)=={'old','last','use_last'}
    a,b = request['old'],request['last']
    names,values,bank = material
    assert a['names']==b['names']
    pick = np.array(request['use_last'],bool)
    assert pick.shape==(16,4)
    look = np.array([[reader.indices(a['names'][i],s,False) for i,s in enumerate(line)] for line in names])
    assert look.min()>=0
    room,lamp,off,on = look.transpose(2,0,1)
    t,i = np.indices(room.shape)
    matrices = np.array(b['matrix'])
    avg = .5*(matrices+a['matrix'])
    last,mean = [(bank@m).reshape(16,4,2,4,4) for m in (matrices,avg)]
    gate = np.where(pick[:,:,None,None,None],last,mean)
    out = {}
    for name,scores in [('last',last),('mean',mean),('gate',gate)]:
        for suffix,addr in [('',scores.argmax(-1)),('_one',decode(scores))]:
            row = addr.reshape(16,4,8)[i,room]
            pred = []
            for x in np.split(values,2):
                bit = x[t,i,4+row[t,i,4+lamp]]
                pred.extend(x[t,i,row[t,i,np.where(bit,on,off)]].tolist())
            out[name+suffix] = dict(address=addr.tolist(),pred=pred)
    return out


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    for line in sys.stdin.buffer:
        obj = json.loads(line)
        if set(obj)=={'public','packet'}:
            material = prepare(obj['public'],obj['packet'])
            out = True
        else:
            out = respond(obj,material)
        print(json.dumps(out,separators=(',',':')),flush=True)
