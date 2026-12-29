"""Freeze the learned update. Drop answers without adding an alternative label."""
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from reader_1269.train import read,save,digest,SEEDS
from learnupdate_1395.train import items,update,worlds

MAIN = 'learn'
MODES = (MAIN,'fixed')
POLICIES = ('active','random','matched')


def train():
    archive = ROOT.parent/'learnupdate_1395/results'
    assert digest(archive/'fit.json')==read(archive/'records.json')['fit.json']
    prior = read(archive/'fit.json')
    return dict(theta=prior['theta'],init=prior['trace'][0]['theta'])


def sample(seed,batch):
    key = 13971000+seed+100*batch
    truth,x,l,r,y,changed = worlds(key,5)
    visible = np.random.default_rng(key+70000).integers(3,size=y.shape)!=0
    visible |= y!=changed
    order = np.array([np.random.default_rng(key+90000+i).permutation(95) for i in range(16)])
    return x,l,r,np.where(visible,changed,-1)[:,:5],y[:,5:].reshape(16,-1),order,truth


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
