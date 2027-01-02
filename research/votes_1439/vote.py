"""Reconsider only actual selected events; no test packet here."""
from pathlib import Path
import sys
import json

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from soft_1438.reader import reader,soft,decode


def vote(item):
    assert set(item)=={'public','state','texts','x','y'}
    public,state = item['public'],item['state']
    weights = np.asarray(public['weights'])
    vocab = {s:i+1 for i,s in enumerate(public['tokens'])}
    score = (np.asarray(public['bank'])@state['matrix']).reshape(16,4,2,4,4)
    addr = np.stack([score.argmax(-1),soft(score),decode(score)]).reshape(3,16,4,8)
    valid = np.zeros((2,16,4,3),int)
    assert len(item['texts'])==len(item['x'])==len(item['y'])==96
    for t,texts in enumerate(item['texts']):
        assert len(texts)==16
        for i,text in enumerate(texts):
            picked = reader.select(text,weights,vocab)
            r,l,c,d = reader.indices(state['names'][i],picked,False)
            assert min(r,l,c,d)>=0
            x = item['x'][t][i]
            for m,row in enumerate(addr[:,i,r]):
                pred = x[row[d if x[4+row[4+l]] else c]]
                for shift in (0,1):
                    valid[shift,i,r,m] += int(pred==item['y'][t-shift][i])
    return dict(votes=valid.tolist(),choice=valid.argmax(-1).tolist())


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    for line in sys.stdin.buffer:
        print(json.dumps(vote(json.loads(line))),flush=True)
