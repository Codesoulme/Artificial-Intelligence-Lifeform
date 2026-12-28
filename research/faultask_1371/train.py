"""Maintain exact histories under a bounded number of erroneous replies."""
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from reader_1269.train import read,save,digest,archive,SEEDS
from itertools import combinations
from verifyone_1370.train import examples,teacher,design,forward
MAIN='hybrid'
METHODS=('none','strict','network','direct','weight',MAIN)
CONDITIONS=('clean','early','late','double')


def train():
    panels={label+'_'+c:[5861700+n,n,3*n//2,96] for label,n in [('six',6),('eight',8),('twelve',12)] for c in CONDITIONS}
    panels['live']=[6861700,6,9,8]
    return dict(panels=panels)


def stimuli(name,args,j,r):
    u,n,k,count=args
    condition=('early' if j%2==0 else 'late') if name=='live' else name.split('_')[1]
    obs=[q[:] for q in r['obs']]
    if condition=='early':
        obs[int(np.random.default_rng(u+30000+j).integers(k))][2]^=1
    pairs=list(combinations(range(n),2))
    np.random.default_rng(u+10000+j).shuffle(pairs)
    positions=np.random.default_rng(u+20000+j).permutation(n).tolist()
    def reply(a,b,step):
        return teacher(r)(a,b)^int(step<dict(clean=0,early=0,late=1,double=2)[condition])
    return obs,pairs+[(i,-1) for i in positions],reply


def encode(old,now,order,table):
    n=len(old)
    full=(1<<(1<<n))-1
    bits=[]
    for i in range(n):
        step=1<<i
        bits.append(full//((1<<step)+1)<<step)
    positive={}
    for a,b in order:
        if b<0:
            positive[a,b]=full^bits[a]
        else:
            mask=0
            for i,x in enumerate((now[a],old[a])):
                for j,y in enumerate((now[b],old[b])):
                    if table[x*4+y]>=.5:
                        mask|=(bits[a] if i else full^bits[a])&(bits[b] if j else full^bits[b])
            positive[a,b]=mask
    return full,bits,positive


def play(old,now,obs,order,reply,mode,params,table,encoded):
    full,bits,positive=encoded
    zero,one=full,0
    def observe(a,b,y):
        nonlocal zero,one
        ok=positive[a,b] if y else full^positive[a,b]
        one=(one&ok)|(zero&~ok) if mode!='strict' else 0
        zero&=ok
    for row in obs:
        observe(*row)
    extra=[]
    while True:
        pool=zero|one
        undo=[j for j,x in enumerate(bits) if pool and not pool&~x]
        hold=[j for j,x in enumerate(bits) if pool and not pool&x]
        q=3-len(extra)
        eligible=[e for e in order if pool&positive[e] and pool&~positive[e] and (mode!='direct' or e[1]<0)]
        if mode=='none' or not q or not eligible:
            return dict(questions=extra,undo=undo,hold=hold,exact=zero.bit_count(),once=one.bit_count())
        if mode in ('hybrid','direct','weight'):
            def gap(e):
                yes=positive[e]
                # Difference between the two remaining volumes.
                return abs((q-1)*(2*(yes&zero).bit_count()-zero.bit_count())+
                           2*(yes&one).bit_count()-one.bit_count())
            smallest=min(map(gap,eligible))
            eligible=[e for e in eligible if gap(e)==smallest]
        idx=0
        if mode in ('hybrid','network','strict') and len(eligible)>1:
            deg=[0]*len(now)
            conflict=deg.copy()
            active=[x if j in undo else now[j] for j,x in enumerate(old)]
            for a,b,y in obs+extra:
                if b>=0:
                    for j in (a,b):
                        deg[j]+=1
                        conflict[j]+=int((active[a]==active[b])!=y)
            x=design(old,now,(undo,hold,deg,conflict),eligible,table)
            idx=int(np.argmax(np.rint(1e6*forward(x,params))))
        a,b=eligible[idx]
        y=reply(a,b,len(extra))
        observe(a,b,y)
        extra.append([a,b,y])


def run_panel(cfg,name,net,table,visible=None):
    args=cfg['panels'][name]
    params=list(map(np.array,net['weights']))
    output=[]
    for j,r in enumerate(examples(*args)):
        old,now=(r['old'],r['now']) if visible is None else visible[j]
        obs,order,reply=stimuli(name,args,j,r)
        encoded=encode(old,now,order,table)
        output.append({m:play(old,now,obs,order,reply,m,params,table,encoded) for m in METHODS})
    return output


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
