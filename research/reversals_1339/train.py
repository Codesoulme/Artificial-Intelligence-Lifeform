"""Paired retention and reversal tests with a common recurrent training stream."""
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from suffix_1338.train import (read,save,digest,SEEDS,fingerprint,sequence,
                              optimize,capture,forecast,predict)
MAIN='mixed'
CASES=('neutral','continue','reverse')


def train():
    return dict(seed=761339,count=512)


def fit_model(seed):
    runs=dict(mixed=optimize(seed,.02*(np.arange(96)%2)),steady=optimize(seed,0.),switch=optimize(seed,.02))
    return {k:v[0] for k,v in runs.items()},{k:v[1] for k,v in runs.items()}


def tasks(fit):
    rng=np.random.default_rng(fit['seed'])
    prefixes=[]
    balanced=[]
    informative=[]
    for _ in range(fit['count']):
        high=np.where(rng.permutation(12)<10,1.,-1.)
        tail=np.where(np.r_[rng.permutation(8),rng.permutation(8)]<4,1.,-1.)
        obs=np.where(rng.random((16,2))<np.array([.8,.2]),1.,-1.)
        prefixes.append(np.column_stack([high,-high]))
        balanced.append(np.column_stack([tail,tail]))
        informative.append(obs)
    stable=np.hstack(informative)
    return np.hstack(prefixes),dict(neutral=np.hstack(balanced),
           **{'continue':stable,'reverse':stable.reshape(16,-1,2)[:,:,::-1].reshape(16,-1)})


def rollout(params,tail,state):
    p,states=sequence(params,tail,state)
    return np.vstack([p,forecast(params,states[-1])])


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
