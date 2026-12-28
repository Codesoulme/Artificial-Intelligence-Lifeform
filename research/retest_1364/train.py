"""Relocate the last lesson without changing its content."""
from pathlib import Path
from itertools import product
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from reader_1269.train import read,save,digest,archive,SEEDS
MAIN='live'
def train():
    out={}
    for s in map(str,SEEDS):
        prior=archive('relesson_1363','fit.json')[s]
        config=[]
        for j,pos in enumerate([0,1,2,3,4,5,0,5]):
            src=prior['lessons'][int(j>=6)]
            assert src['target']==5
            order=list(range(6))
            order[pos],order[5]=5,pos
            config.append(dict(pos=pos,values=[src['values'][k] for k in order],ids=[src['ids'][k] for k in order]))
        out[s]=config
    return out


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
