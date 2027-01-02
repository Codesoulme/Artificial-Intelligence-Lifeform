"""Only names, observed values and selected feedback are available to this process."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'robust_1424'))
import learner as base


def main():
    tables = [[[], [], []] for _ in range(16)]
    matrix = np.zeros((16, 32, 4))
    r = np.ones(16)
    weights, vocab, bank = base.public(json.loads(sys.stdin.buffer.readline()))
    lanes = np.arange(16)
    for t, line in enumerate(sys.stdin.buffer):
        texts, obs = json.loads(line)
        x = np.asarray(obs)
        request = dict(questions=texts, observations=obs, policy=dict(name='entropy', seed=0, round=t))
        picks = base.decide(request, tables, matrix, weights, vocab, bank)
        print(json.dumps(picks), flush=True)
        y = np.array(json.loads(sys.stdin.buffer.readline()))
        assert y.shape==(16,) and ((y>=0)&(y<4)).all()
        names = [base.select(texts[k][i], weights, vocab) for i,k in enumerate(picks)]
        before = np.array([base.indices(tables[i], s, False) for i,s in enumerate(names)])
        room,lamp,off,on = np.maximum(before,0).T
        row = (bank@matrix).argmax(2).reshape(16,4,8)[lanes,room]
        v = x[picks,lanes]
        bit = v[lanes,4+row[lanes,4+lamp]]
        prediction = v[lanes,row[lanes,np.where(bit,on,off)]]
        agree = (before.min(1)<0)|(prediction==y)
        r = np.clip(.9*r+.1*agree,.2,1.)
        slots = np.array([base.indices(tables[i], s, True) for i,s in enumerate(names)])
        base.update(matrix,bank,slots,v,y,r)
        print(json.dumps(dict(names=tables,matrix=matrix.tolist(),r=r.tolist()),allow_nan=False), flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    main()
