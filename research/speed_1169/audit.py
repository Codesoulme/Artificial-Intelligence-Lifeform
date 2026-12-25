"""Scalar audit of the released decisions, scoring, model selection and Core trace."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
import gzip
import hashlib
import itertools
import json
import sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
core=ROOT/'core/journey'
if not core.is_dir():core=ROOT/'github_core/core/journey'
sys.path.insert(0,str(core))
from person import Backbone,Person,public_seed,digest


def check_fit(fit):
    chosen=fit['chosen']
    ref=[1,2,3,3]
    assert chosen['counter']==[ref,ref] and chosen['latest']==[[3]*4]*2
    tables=[list(v) for v in itertools.product(range(4),repeat=4) if list(v)==sorted(v) and all(a>=j for j,a in enumerate(v))]
    def cost(a):return sum(abs(x-y) for x,y in zip(a,ref))
    assert fit['tables']==sorted(tables,key=lambda a:(cost(a),a))
    assert fit['pairs']==sorted([[a,b] for a in tables for b in tables],key=lambda p:(sum(map(cost,p)),p))
    for method,grid in [('single','tables'),('gap','pairs'),('bayes','grid')]:
        assert len(fit[grid])==len(fit[method])
        best=fit[grid][fit[method].index(min(fit[method]))]
        assert chosen[method]==([best,best] if method=='single' else best)


def check_row(w,mode,branch,m,queries,answers,states,preds,chosen):
    y=w['truth'][branch]
    cut=w['cut']
    a=[0]*10
    prev=prior=w['initial']
    levels=[.5,.5] if m=='bayes' else [2,2]
    last=[None,None]
    threshold=.5 if m=='bayes' else 2
    revealed=False
    assert len(queries)==len(states)==len(preds)==24 and len(answers)==21
    for t,votes in enumerate(w['votes']):
        assert len(votes)==4
        first=w['order'][t]
        order=[(first+i)%4 for i in range(4)]
        preferred=[j for j in order if (len(set(votes[j]))-1)==t%2]
        assert queries[t]==(preferred[0] if mode=='alternate' and preferred else first)
        changed=None
        if t>=3:
            j=t-3
            addr=queries[j]
            hist=w['votes'][j][addr]
            c=len(set(hist))-1
            hit=int(sorted(hist)[1]==y[j][addr])
            assert answers[j]==hit
            gap=100 if last[c] is None else j-last[c]
            before=levels[c]>=threshold
            if m=='bayes':
                h,e=chosen[m]
                p=levels[c]
                for _ in range(0 if last[c] is None else gap):p=p*(1-h)+(1-p)*h
                likelihood=1-e if hit else e
                levels[c]=p*likelihood/(p*likelihood+(1-p)*(1-likelihood))
            else:
                table=chosen[m][int(gap>2)]
                levels[c]=table[levels[c]] if hit else 3-table[3-levels[c]]
            last[c]=j
            if not revealed and y[j][addr]!=w['truth']['keep'][j][addr]:
                revealed=True
                a[6]=int(before!=bool(hit))
                a[7]=int(a[6] and (levels[c]>=threshold)!=before)
                if a[7]:changed=c
        assert all(abs(v-u)<1e-10 for v,u in zip(levels,states[t],strict=True))
        for i,v in enumerate(votes):
            c=len(set(v))-1
            maj=sorted(v)[1]
            assert preds[t][i]==(maj if levels[c]>=threshold else 1-maj)
            if preds[t][i]!=y[t][i]:
                a[1]+=1
                a[2]+=int(prev[i]==prior[i]==y[t][i])
                if cut+3<=t<cut+10:
                    a[0]+=1
                    a[4+int(revealed)]+=1
                a[3]+=int(cut<=t<cut+3)
                a[8]+=int(changed==c)
                a[9]+=int(t==23)
        prev,prior=preds[t],y[t]
    return a


def check_core(demo,ref):
    seed=demo['seed']
    b=Backbone(public_seed(seed))
    keys=demo['keys']
    q,labels,states,preds=ref
    assert len(demo['trace'])==24
    before=[2,2,2,3,2,3]
    count=0
    prev=None
    for t,step in enumerate([demo['birth']]+demo['trace'],-1):
        p=Person.restore(step['state'],step['sha'],'core',seed,b)
        assert digest(p.state())==step['sha']
        now=p.directions(keys).tolist()
        if t==-1:assert now==before
        else:
            assert step['before']==before and step['now']==now and now[2:]==[2,3,2,3]
            assert step['reference']==preds[t]
            if t>=3:
                note=step['feedback']
                assert note[:2]==[t-3,q[t-3]] and note[3]==labels[t-3]
                assert set(np.flatnonzero((prev!=p.places).any(axis=1)))<={keys[note[2]]}
            else:assert step['feedback'] is None and np.array_equal(prev,p.places)
            count+=sum(x!=y for x,y in zip(step['pred'],preds[t],strict=True))
        prev=p.places
        before=now
    assert count==demo['mismatch']


def audit(dest):
    r=json.loads((dest/'report.json').read_bytes())
    seeds=r['seeds']
    assert seeds in ([116900],list(range(116901,117029)))
    check_fit(r['fit'])
    methods=['counter','latest','single','bayes','gap']
    branches=['keep','split','unanimous','both','return']
    waiting={(f'{a}/{b}/{c}',s) for s in seeds for a in ['alternate','random'] for b in branches for c in methods}
    totals={}
    ws={}
    with gzip.open(dest/'events.jsonl.gz','rt') as stream:
        for s in seeds:
            w=json.loads(next(stream));ws[s]=w
            assert w['seed']==s and 9<=w['cut']<=14 and len(w['votes'])==24
            for t,votes in enumerate(w['votes']):
                for j,v in enumerate(votes):
                    for branch in branches:
                        flip=t>=w['cut'] and (branch=='both' or (branch=='return' and t<w['cut']+5)
                              or (branch=='split' and len(set(v))>1) or (branch=='unanimous' and len(set(v))==1))
                        assert w['truth'][branch][t][j]==w['truth']['keep'][t][j]^int(flip)
        for line in stream:
            key,s,q,ans,states,preds=json.loads(line)
            waiting.remove((key,s))
            stats=check_row(ws[s],*key.split('/'),q,ans,states,preds,r['fit']['chosen'])
            assert stats==r['scores'][key][seeds.index(s)],(key,s,stats)
            totals[key]=[x+y for x,y in zip(totals.get(key,[0]*10),stats,strict=True)]
            if key=='alternate/both/gap' and s==seeds[0]:reference=(q,ans,states,preds)
    assert not waiting and totals==r['totals']
    demo=json.loads((dest/'core.json').read_bytes())
    assert demo['seed']==seeds[0]
    check_core(demo,reference)
    print('audited',len(seeds)*50,'trajectories and 25 Core states')


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]))
