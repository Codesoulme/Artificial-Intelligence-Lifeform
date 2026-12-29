"""Fit an option-shared readout solely from the opposite T1401 checkpoint."""
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from reader_1269.train import read,save,digest,SEEDS
from jointfast_1401.train import task,answer

MAIN = 'learn'
MODES = ('native','before','delta',MAIN,'shuffle','native_perm','delta_perm','learn_perm')
WRITES = ('joint','early','late')


def archive(file):
    source = ROOT.parent/'jointfast_1401/results'
    assert digest(source/file)==read(source/'records.json')[file]
    return read(source/file)


def features(before,after):
    diff = after-before
    fields = []
    for values in (before,after,diff):
        centered = values-values.mean(-1,keepdims=True)
        scale = np.linalg.norm(centered,axis=-1,keepdims=True)
        fields.extend((centered/np.maximum(1.e-12,scale),np.eye(4)[values.argmax(-1)]))
    magnitude = np.log(np.maximum(1.e-12,np.linalg.norm(diff,axis=-1,keepdims=True)))
    return np.stack(fields+[magnitude*a for a in fields[::2]],axis=-1)


def fit(seed):
    logs = archive(f'{seed}.json.gz')
    labels = np.array(archive('fit.json')['targets'][str(seed)])
    initial = np.array(logs['initial']['scores'])
    targets = np.empty((16,16),int)
    inputs,lessons = [],[]
    for i,row in enumerate(logs['results']['joint']['history']):
        targets[:,8*(i%2):8*(i%2)+8] = labels[i]
        end = 8 if i==0 else 16
        inputs.append(features(initial[:,:end],np.array(row['scores'])[:,:end]))
        lessons.append(targets[:,:end].copy())
    x = np.concatenate(inputs,1).reshape(-1,9)
    y = np.eye(4)[np.concatenate(lessons,1)]
    mean = x.mean(0)
    scale = np.maximum(1.e-9,x.std(0))
    a = (x-mean)/scale
    out = dict(source=seed,mean=mean.tolist(),scale=scale.tolist())
    for name,response in [('learn',y),('shuffle',np.roll(y,1,axis=0))]:
        w = np.linalg.solve(a.T@a+np.eye(9),a.T@(response.ravel()-.25))
        out[name] = w.tolist()
    return out


def train():
    return {str(a):fit(b) for a,b in zip(SEEDS,SEEDS[::-1],strict=True)}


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
