"""Construct paired environments. Full world membership is for the simulator and scorer."""
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from reader_1269.train import read,save,digest,SEEDS
from faultreview_1390.train import menu, read_archive

MAIN = 'expand'
MODES = (MAIN,'closed')
KINDS = ('clean','feedback','storage','review')


def operator_ids(start,j,index):
    rng = np.random.default_rng(start+j)
    ids = []
    for _ in range(256):
        values = rng.integers(0,4,24)
        while values[1]==index%4:
            values[1] = rng.integers(0,4)
        ids.append(int(rng.integers(12)))
        rng.permutation(12)
    return ids


def train():
    streams = read_archive('fit.json')['records']
    assert [len(r['tables']) for r in streams]==[3,26,15,9,9,9,0,0]
    result = {}
    for seed in SEEDS:
        rows = []
        for j,r in enumerate(streams[:6]):
            first = menu(seed+200200,j,r)
            second = menu(seed+210200,j,r)
            tokens = [operator_ids(start+seed,j,r['index']) for start in (9919200,9929200)]
            rows.append(dict(tokens=tokens,tables=r['tables'],first=first.tolist(),second=second.tolist()))
        result[str(seed)] = rows
    return dict(panels=result)


def schedule(n):
    for k in range(n):
        yield [k,'clean',-1,0]
        for name,limit in [('feedback',6),('storage',6),('review',3)]:
            for t in range(limit):
                for delta in (1,2,3):
                    yield [k,name,t,delta]


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    before=time.perf_counter_ns()
    result=train()
    duration=time.perf_counter_ns()-before
    if len(sys.argv)==1:
        assert result==read(ROOT/'results/fit.json')
    else:
        save(Path(sys.argv[1]),'fit.json',result)
        save(Path(sys.argv[1]),'fit-time.json',dict(ns=duration))
    print('Locked instructions',len(result))
