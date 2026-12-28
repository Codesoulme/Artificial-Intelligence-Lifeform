"""Keep question selection separate from the synthetic source of answers."""
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from joint_1329.train import (read,save,digest,SEEDS,fingerprint,Evidence,
                             fit_model,tasks as samples)

MAIN='info'
CASES=('merged','override','broken')
ARMS=('random','entropy','info')


def train():
    return dict(seed=761330,count=48,n=16,q=40)


def tasks(fit):
    for key,lessons,x,y,keys,flags in samples(fit):
        if key.split('/')[0] in CASES:
            yield key,lessons,x[:16],y[:16],x[16:],y[16:],keys,flags


def memory(rows):
    mem=Evidence(len(rows[0][0]))
    for row in rows:
        mem.write(row,mem.version)
    return mem


def choose(mem,models,arm,candidates):
    if arm=='random':
        return 0
    _,p=mem.infer(models,candidates)['learned']
    entropy=-(p*np.log(np.maximum(p,1e-300))).sum(1)
    if arm==MAIN:
        count=p.shape[1]
        mass=np.minimum(1,p[:,-1]*count)
        entropy-=mass*np.log(count)
    return int(np.argmax(entropy>=entropy.max()-1e-10))


def predict(mem,models,queries):
    actions,p=mem.infer(models,queries)['learned']
    return dict(actions=actions,p=np.rint(p*1e7).astype(int).tolist())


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
    print('Locked evaluation archives',len(result))
