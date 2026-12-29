"""Generate policies and invert their response histories without observed question identities."""
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
from train import MODES,read,save,schedule


def pick(matrix,weights,used):
    totals = np.stack([(matrix==v).T@weights for v in range(4)])
    scores = (totals**2).sum(0)
    if scores.min()==weights.sum()**2:
        return None
    if used:
        scores[list(used)] = np.iinfo(scores.dtype).max
    return int(scores.argmin())


def unused(used):
    return next(i for i in range(256) if i not in used)


def planner(matrix,mode):
    @lru_cache(maxsize=None)
    def state(prefix):
        if not prefix:
            return np.zeros(len(matrix),dtype=np.int64),()
        before = prefix[:-1]
        misses,past = state(before)
        q = choose(before)
        if q is None:
            return misses,past
        return misses+(matrix[:,q]!=prefix[-1]),past+(q,)

    @lru_cache(maxsize=None)
    def choose(prefix):
        misses,used = state(prefix)
        if mode=='random':
            return len(prefix)
        if mode=='robust':
            weights = np.where(misses==0,3*(8-len(prefix)),(misses==1).astype(int))
        else:
            weights = (misses==0).astype(np.int64)
        q = pick(matrix,weights,used)
        if q is None and mode!='stop':
            return unused(used)
        return q
    return choose


def initial(j,matrix,policy,event):
    k,kind,turn,delta = event
    word,queries = [],[]
    for t in range(6):
        q = policy(tuple(word))
        if q is None:
            word.append((j+t)%4)
            continue
        value = int(matrix[k,q])
        word.append((value+delta)%4 if kind=='feedback' and t==turn else value)
        queries.append(q)
    if kind=='storage':
        word[turn] = (word[turn]+delta)%4
    return tuple(word),queries


def review(matrix,support,ask):
    candidates = np.array(sorted(support),int)
    spent = np.array([support[i] for i in candidates],int)
    log = []
    while len(candidates)>1 and len(log)<3:
        weights = np.where(spent==0,3*(2-len(log)),1)
        used = [item[0] for item in log]
        q = pick(matrix[candidates],weights,used)
        if q is None:
            q = unused(used)
        y = ask(q,len(log))
        spent += matrix[candidates,q]!=y
        candidates,spent = candidates[spent<=1],spent[spent<=1]
        log.append([q,y,len(candidates)])
    return int(candidates[0]) if len(candidates)==1 else -1,log


def run_stream(j,row,method):
    matrix = np.array(row['first'],np.int64)
    second = np.array(row['second'],np.int64)
    policy = planner(matrix,method)
    index = {}
    records = []
    for event in schedule(len(matrix)):
        word,trace = initial(j,matrix,policy,event)
        k,kind,turn,_ = event
        spent = int(kind=='storage' or (kind=='feedback' and turn<len(trace)))
        support = index.setdefault(word,{})
        support[k] = min(spent,support.get(k,1))
        records.append((event,word,trace))
    results = []
    for event,word,trace in records:
        k,kind,turn,delta = event
        def ask(q,t):
            value = int(second[k,q])
            return (value+delta)%4 if kind=='review' and turn==t else value
        choice,log = review(second,index[word],ask)
        results.append([list(word),trace,len(index[word]),choice,log])
    return results


def run(dest,seed,fit):
    output = [{name:run_stream(j,row,name) for name in MODES}
              for j,row in enumerate(fit['panels'][str(seed)])]
    save(dest,str(seed)+'.json.gz',dict(seed=seed,output=output))
    print('Collected six-slot policies',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    destination, _, _, number, _, config = sys.argv[1:]
    run(Path(destination),int(number),read(Path(config)))
