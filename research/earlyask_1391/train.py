"""Prepare new question banks for the six nonempty development streams."""
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from reader_1269.train import read,save,digest,SEEDS
from faultreview_1390.train import menu, read_archive

MAIN = 'robust'
MODES = (MAIN,'stop','extend','random')
KINDS = ('clean','feedback','storage','review')


def train():
    streams = read_archive('fit.json')['records']
    assert [len(r['tables']) for r in streams]==[3,26,15,9,9,9,0,0]
    result = {}
    for seed in SEEDS:
        rows = []
        for j,r in enumerate(streams[:6]):
            first = menu(seed+100100,j,r)
            second = menu(seed+110100,j,r)
            rows.append(dict(first=first.tolist(),second=second.tolist()))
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
