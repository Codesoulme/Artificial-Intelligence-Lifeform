"""Final snapshot only. Compare independent, bijective and weakly penalized addresses."""
import itertools
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from assignment_1436.reader import reader,prepare,decode

OPTIONS = np.array(list(itertools.product(range(4),repeat=4)))
COST = np.log(3.)*np.array([4-len(set(v)) for v in OPTIONS])


def soft(scores):
    values = scores[...,np.arange(4),OPTIONS].sum(-1)-COST
    return OPTIONS[values.argmax(-1)]


def respond(state,material):
    assert set(state)=={'names','matrix'}
    names,x,bank = material
    scores = (bank@np.asarray(state['matrix'])).reshape(16,4,2,4,4)
    take = np.array([[reader.indices(state['names'][i],a,False) for i,a in enumerate(row)] for row in names])
    assert take.min()>=0
    room,lamp,off,on = np.tile(take,(2,1,1)).transpose(2,0,1)
    t,i = np.indices(room.shape)
    result = {}
    for name,addr in [('last',scores.argmax(-1)),('last_one',decode(scores)),('soft',soft(scores))]:
        row = addr.reshape(16,4,8)[i,room]
        bit = x[t,i,4+row[t,i,4+lamp]]
        pred = x[t,i,row[t,i,np.where(bit,on,off)]]
        result[name] = dict(pred=pred.tolist(),address=addr.tolist())
    return result


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    for line in sys.stdin.buffer:
        item = json.loads(line)
        if set(item)=={'public','packet'}:
            material = prepare(item['public'],item['packet'])
            out = True
        else:
            out = respond(item,material)
        print(json.dumps(out,separators=(',',':')),flush=True)
