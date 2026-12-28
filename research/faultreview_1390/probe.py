"""Only the six observed symbols and the requested review replies cross into the policy."""
from pathlib import Path
import sys

import numpy as np
from train import MODES,read,save,read_archive,replay,menu,archived,key


def select(matrix,available,spent,asked,random):
    if random:
        return len(asked)
    # Each still-clean option contributes one unit to every possible reply.
    weights = np.where(spent,1,3*(2-len(asked)))
    masses = np.stack([np.sum((matrix[available]==v)*weights[:,None],axis=0) for v in range(4)])
    masses += int((~spent).sum())
    costs = (masses**2).sum(0)
    costs[asked] = np.iinfo(costs.dtype).max
    return int(costs.argmin())


def decide(method,values,record,support,matrix,ask):
    if method=='legacy':
        answer = replay(record['votes'],values)['choice']
        return [-1 if answer is None else answer,[]]
    mask = {'early':3,'late':5}.get(method,7)
    flags = np.array(support.get(key(values),[]),dtype=int)
    candidates = np.flatnonzero(flags&mask)
    spent = (flags[candidates]&1)==0
    log = []
    while len(candidates)>1 and method!='silent' and len(log)<3:
        q = select(matrix,candidates,spent,[step[0] for step in log],method=='random')
        reply = ask(q,len(log))
        fault = matrix[candidates,q]!=reply
        valid = ~(spent&fault)
        candidates = candidates[valid]
        spent = (spent|fault)[valid]
        log.append([q,reply,len(candidates)])
    choice = int(candidates[0]) if len(candidates)==1 else -1
    return [choice,log]


def trial(case,stream,matrix):
    true,kind,turn,delta,values = case
    def ask(q,t):
        assert true>=0
        y = int(matrix[true,q])
        return (y+delta)%4 if kind=='review' and turn==t else y
    return {mode:decide(mode,values,stream['source'],stream['support'],matrix,ask) for mode in MODES}


def run(dest,seed,fit):
    raw = read_archive(str(seed)+'.json.gz')
    results = []
    for j,stream in enumerate(fit['streams']):
        r = stream['source']
        matrix = menu(seed,j,r)
        events = stream['trials']+archived(seed,j,r,raw)
        results.append([trial(event,stream,matrix) for event in events])
    save(dest,str(seed)+'.json.gz',dict(seed=seed,results=results))
    print('Tested causal and post-write faults',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    destination, _, _, number, _, config = sys.argv[1:]
    run(Path(destination),int(number),read(Path(config)))
