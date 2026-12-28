"""Use only the second half of the development archives from T1310."""
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from retraction_1308.train import read,save,digest,SEEDS,teacher,universe,recall

MAIN='two'
METHODS=('plain','weighted','hold','reopen','reserve','extra',MAIN,'long')
FAULTS={'none':(),'first':(1,),'last':(12,),'early':(1,2),'middle':(6,7),'late':(11,12),
        'spaced':(1,9),'three':(2,5,8)}


def prior(name):
    folder=ROOT.parent/'balance_1310/results'
    assert digest(folder/name)==read(folder/'records.json')[name]
    return read(folder/name)


def train():
    return prior('fit.json')[16:]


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
    print('Locked write decisions',len(result))
