"""Decide from selected feedback only. No import of a world or a test packet."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'extend288_1429'))
from learner import public,select,indices


def route(data):
    assert set(data)=={'public','old','text','obs','feedback'}
    weights,vocab,bank = public(data['public'])
    old = data['old']
    known = old['names']
    addr = (bank@np.asarray(old['matrix'])).argmax(-1).reshape(16,4,8)
    count = np.zeros((16,4),int)
    hits = np.zeros_like(count)
    assert len(data['text'])==96
    for line,values,feedback in zip(data['text'],data['obs'],data['feedback'],strict=True):
        assert len(line)==16
        for i,(q,x,y) in enumerate(zip(line,values,feedback,strict=True)):
            names = select(q,weights,vocab)
            room,lamp,off,on = indices(known[i],names,False)
            assert min(room,lamp,off,on)>=0
            row = addr[i,room]
            answer = x[row[on if x[4+row[4+lamp]] else off]]
            count[i,room] += 1
            hits[i,room] += int(answer==y)
    switch = (count>=8)&(2*hits<count)
    return dict(count=count.tolist(),hits=hits.tolist(),switch=switch.tolist())


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    for line in sys.stdin.buffer:
        print(json.dumps(route(json.loads(line))),flush=True)
