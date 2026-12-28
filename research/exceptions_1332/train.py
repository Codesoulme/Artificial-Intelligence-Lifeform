"""Marginalize selective exceptions while holding acquisition fixed."""
from pathlib import Path
import sys
import time
import math
from itertools import combinations
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from stopping_1331.train import (read,save,digest,SEEDS,CASES,fingerprint,Evidence,
                                fit_model,tasks,memory,path)
MAIN='local'
ARMS=('original','plain','split','local')


def train():
    return dict(seed=761332,count=48,n=16,q=40,threshold=20000000)


def infer(mem,models,questions):
    labels=sorted(mem.labels)
    assert 0<len(labels)<=6
    rows=mem.active()
    values={y:i for i,y in enumerate(labels)}
    k=len(values)
    d=mem.d
    ans,p=mem.infer(models,questions)['learned']
    out={'original':dict(actions=ans,p=np.rint(p*1e7).astype(int).tolist())}
    baseline=np.array([1/6]*k+[(6-k)/6])
    totals=np.zeros((3,len(questions),k+1))
    mass=np.zeros(3)
    onehot=np.eye(k+1)
    for size in range(1,5):
        for cols in combinations(range(d),size):
            prior=1/math.comb(d,size)
            keys=[tuple(x[j] for j in cols) for x,y in rows]
            queries=[tuple(x[j] for j in cols) for x in questions]
            num=len(set(keys))
            evidence=prior*6.**(-num)
            data={}
            for key,(_,y) in zip(keys,rows):
                if data.setdefault(key,values[y])!=values[y]:
                    break
            else:
                pred=np.array([onehot[data[q]] if q in data else baseline for q in queries])
                totals+=evidence*pred
                mass+=evidence
            for j in range(d):
                if j in cols:
                    continue
                for u in range(3):
                    parts={}
                    for key,(x,y) in zip(keys,rows):
                        key2=(key,x[j]==u)
                        if parts.setdefault(key2,values[y])!=values[y]:
                            break
                    else:
                        both=len(parts)-num
                        same=sum(int(v==parts.get((key,False))) for (key,flag),v in parts.items() if flag)
                        prior_gate=evidence/(3*(d-size))
                        weights=np.array([prior_gate*6.**(-both),
                                          prior_gate*.75**same*.05**(both-same)])
                        votes=np.broadcast_to(baseline,(2,len(queries),k+1)).copy()
                        for i,(key,x) in enumerate(zip(queries,questions)):
                            flag=x[j]==u
                            if (key,flag) in parts:
                                votes[:,i]=onehot[parts[key,flag]]
                            elif (key,not flag) in parts:
                                votes[1,i]=.3*baseline+.7*onehot[parts[key,not flag]]
                        totals[1:]+=votes*weights[:,None,None]
                        mass[1:]+=weights
    for arm,total,z in zip(ARMS[1:],totals,mass):
        probs=total/z if z else np.tile(onehot[-1],(len(questions),1))
        assert np.allclose(probs.sum(1),1,rtol=0,atol=1e-10)
        actions=[labels[i] if i<k and v[i]>=.75-1e-12 else -1 for i,v in zip(probs.argmax(1),probs)]
        out[arm]=dict(actions=actions,p=np.rint(probs*1e7).astype(int).tolist())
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
    print('Locked evaluation archives',len(result))
