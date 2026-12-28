"""Allow a frozen pair scorer to compare an uncertain value to a fixed one."""
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from reader_1269.train import read,save,digest,archive,SEEDS
from itertools import combinations
from multiedit_1368.train import examples,constraints,chain
from askrepair_1369.train import menu,features,forward
MAIN='mixed'
METHODS=('none','pair','single','random',MAIN,'balance','all')


def train():
    return dict(panels={'six':[5761706,6,9,128],'eight':[5761708,8,12,128],
                        'twelve':[5761712,12,18,128],'live':[6761700,6,9,8],
                        'old6':[5761696,6,9,128],'old8':[5761698,8,12,128],'old12':[5761702,12,18,128]})


def teacher(r):
    true=[a if j in r['bad'] else r['now'][j] for j,a in enumerate(r['old'])]
    return lambda a,b:int(true[a]==(r['now'][a] if b<0 else true[b]))


def status(old,now,obs,table):
    pairs=[row for row in obs if row[1]>=0]
    n=len(old)
    def solve(x,y,reverse):
        edges=constraints(dict(old=x,now=y,obs=pairs),table)
        for j,b,v in obs:
            if b<0:
                bit=(1-v)^reverse
                edges.append((j,j,[(bit,bit)]))
        return chain(n,edges)
    undo=solve(old,now,0)
    hold=solve(now,old,1)
    assert not set(undo)&set(hold)
    active=[old[j] if j in undo else now[j] for j in range(n)]
    degree=[0]*n
    conflict=[0]*n
    for a,b,y in pairs:
        for j in [a,b]:
            degree[j]+=1
            conflict[j]+=int((active[a]==active[b])!=y)
    return undo,hold,degree,conflict


def design(old,now,summary,items,table):
    undo,hold,deg,conf=summary
    n=len(old)
    expanded=undo,hold+list(range(n,2*n)),deg+[0]*n,conf+[0]*n
    return features(old+now,now+now,expanded,[(a,n+a if b<0 else b) for a,b in items],table)


def play(old,now,initial,order,positions,reply,mode,params,table):
    n=len(old)
    obs=initial[:]
    pairs=order[:]
    if mode=='all':
        obs.extend([a,b,reply(a,b)] for a,b in pairs)
    if mode=='balance':
        bits=((np.arange(2**n)[:,None]>>np.arange(n))&1).astype(bool)
        v=np.where(bits,np.array(old),np.array(now))
        for a,b,y in obs:
            v=v[(v[:,a]==v[:,b])==y]
    while True:
        summary=status(old,now,obs,table)
        undo,hold=summary[:2]
        single=[(a,-1) for a in positions if a not in undo and a not in hold]
        options=(pairs if mode in ('pair','mixed','balance') else [])+([] if mode=='pair' else single)
        if mode in ('none','all') or len(obs)>=len(initial)+3 or not single or not options:
            return dict(undo=undo,hold=hold,questions=obs[len(initial):])
        if mode=='random':
            index=0
        elif mode=='balance':
            def yes(a,b):
                return v[:,a]==(v[:,b] if b>=0 else now[a])
            index=min(range(len(options)),key=lambda i:abs(2*int(yes(*options[i]).sum())-len(v)))
        else:
            scores=forward(design(old,now,summary,options,table),params)
            index=int(np.argmax(np.rint(scores*1e6)))
        a,b=options[index]
        if b>=0:
            pairs.remove((a,b))
        y=reply(a,b)
        obs.append([a,b,y])
        if mode=='balance':
            v=v[yes(a,b)==y]


def run_panel(cfg,name,net,table,visible=None):
    u,n,k,count=cfg['panels'][name]
    result=[]
    params=list(map(np.array,net['weights']))
    modes=['none','pair','all'] if name.startswith('old') else METHODS
    for i,r in enumerate(examples(u,n,k,count)):
        old,now=(r['old'],r['now']) if visible is None else visible[i]
        order=menu(r,u+10000+i)
        positions=np.random.default_rng(u+20000+i).permutation(n).tolist()
        result.append({m:play(old,now,r['obs'],order,positions,teacher(r),m,params,table) for m in modes})
    return result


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
