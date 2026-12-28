"""Rebuild the environment, decode both networks and check each replay operation."""
from pathlib import Path
from collections import Counter
from itertools import product
import sys
import math
import numpy as np
from train import ROOT,read


def scenes(u,n,k,count,double):
    rnd=np.random.default_rng(u)
    menu=[(a,b) for a in range(n) for b in range(a+1,n)]
    for i in range(count):
        old=rnd.integers(0,4,n).tolist()
        now=[(a+b)%4 for a,b in zip(old,rnd.integers(1,4,n).tolist())]
        if double:
            bad=rnd.choice(n,size=2,replace=False).tolist()
        else:
            bad=[] if i%5==0 else [int(rnd.integers(0,n))]
        pairs=[menu[x] for x in rnd.choice(len(menu),size=k,replace=False)]
        def outcomes(indices):
            v=[x if j in indices else now[j] for j,x in enumerate(old)]
            return [int(v[a]==v[b]) for a,b in pairs]
        answers=outcomes(bad)
        possible=[z for z in [None]+list(range(n)) if outcomes([z])==answers]
        votes=Counter(t for pair,x,y in zip(pairs,outcomes([]),answers) if x!=y for t in pair)
        best=[q for q,c in votes.items() if c==max(votes.values())]
        yield old,now,bad,[(a,b,y) for (a,b),y in zip(pairs,answers)],possible,best[0] if len(best)==1 else None


def decode(net,raw):
    w,b,v,d=map(np.array,net['weights'])
    table={}
    for a,c,t,y in product(range(4),range(4),range(4),range(2)):
        x=b.copy()
        active=[a,4+c,8+t,12+y] if raw else [j for j,z in enumerate([a==t,c==t,y]) if z]
        for j in active:
            x+=w[j]
        table[a,c,t,y]=float(np.tanh(x)@v)
    def run(old,now,obs):
        z=[float(d[0])]*len(now)+[0.]
        for a,c,y in obs:
            z[a]+=table[old[a],now[a],now[c],y]
            z[c]+=table[old[c],now[c],now[a],y]
        weights=[math.exp(x-max(z)) for x in z]
        return [x/sum(weights) for x in weights]
    return run


def readout(step,j):
    return [max(range(4),key=lambda k:a[k]+b[k]) for a,b in step['reads'][j]['score'][:6]]


def inspect(data,j,old,now,k):
    wanted=[]
    prev=None
    faults=0
    count=0
    for name in ['first','edits','again']:
        if name=='again':
            assert data['restored'][j]==data['before' if k is not None else 'current'][j]
            if k is None:
                assert prev==data['begin'][j]
            else:
                wanted=old[:]
            prev=data['begin'][j]
        assert len(data[name])==6
        for i,step in enumerate(data[name]):
            if prev is not None:
                assert step['before'][j]==prev
            prev=step['after'][j]
            active=name!='again' or k not in (i,None)
            assert step['destinations'][j]==(i if active else None)
            val=(old if name=='first' else now)[i]
            assert step['values'][j]==val
            if not active:
                assert step['before'][j]==prev and step['stats'][j] is None
            else:
                if name=='first':
                    wanted.append(val)
                else:
                    wanted[i]=val
                assert set(step['stats'][j])=={'m2.','m4.'}
            n=len(wanted)
            r=step['reads'][j]
            pred=readout(step,j)[:n]
            count+=n
            faults+=sum(x!=y for x,y in zip(pred,wanted,strict=True))
            faults+=int(pred!=r['reverse'][:n] or r['scoreGap']>1e-6 or r['coverGap']>1e-6)
            faults+=sum(sum(x)<=.99*len(x) for x in r['coverage'][:n])
            for a in (step['stats'][j] or {}).values():
                faults+=int(a['rank']!=n or a['current']>1e-6 or a['spill']>1e-6)
    return count,faults,pred


def audit(root):
    panels=dict(four=[5761674,4,5,320,False],six=[5761676,6,9,320,False],eight=[5761678,8,12,320,False],
                double=[6761670,6,9,320,True],live=[7761670,6,9,8,False])
    assert read(root/'fit.json')==dict(seeds=[3761670,4761670],steps=1600,count=4096,panels=panels)
    rows=read(root/'decisions.json.gz')
    slots=[[[18,26,34],[18,26,35],[19,26,34],[17,26,34],[16,26,34],[18,24,35],[18,27,35],[18,25,35]],
           [[19,24,34],[19,24,35],[16,24,34],[18,24,34],[17,24,34],[19,26,35],[19,25,35],[19,27,35]]]
    groups={}
    checks={}
    for turn,key in enumerate(('282000','283000')):
        data=read(root/(key+'.json.gz'))
        assert data['items']==slots[turn][::1-2*turn] and data['seed']==int(key)
        decoders={m:decode(v,m=='raw') for m,v in data['nets'].items()}
        for m,model in decoders.items():
            total=0.
            for old,now,bad,obs,_,_ in scenes(3761670+turn*1000000,4,5,4096,False):
                p=model(old,now,obs)
                total-=math.log(p[bad[0] if bad else -1])
            assert abs(total/4096-data['nets'][m]['final'])<1e-10
        for panel,args in panels.items():
            label=key+'/'+panel
            stats={m:Counter() for m in ['relation','raw','hidden','vote','exact']}
            assert len(rows[label])==args[3]
            faults=reads=0
            for j,(old,now,bad,obs,possible,vote) in enumerate(scenes(*args)):
                r=rows[label][j]
                seen=readout(data['first'][-1],j) if panel=='live' else old
                latest=readout(data['edits'][-1],j) if panel=='live' else now
                choices=dict(vote=vote,exact=possible[0] if len(possible)==1 else None)
                for m in ['relation','raw','hidden']:
                    p=decoders['raw' if m=='raw' else 'relation'](latest if m=='hidden' else seen,latest,obs)
                    d=data['panels'][panel][m][j]
                    assert max(abs(a-b) for a,b in zip(p,d['prob'],strict=True))<1e-10
                    candidates=[a for a,x in enumerate(p[:-1]) if x>=.95]
                    choices[m]=candidates[0] if candidates else None
                    assert choices[m]==d['choice']
                count,err,end=inspect(data,j,old,now,choices['relation']) if panel=='live' else (0,0,None)
                assert r==dict(choices=choices,possible=possible,bad=bad,faults=err,checks=count,final=end)
                faults+=err
                reads+=count
                for m,pick in choices.items():
                    c=stats[m]
                    c['needed']+=int(choices['exact'] is not None)
                    c['found']+=int(pick is not None and pick==choices['exact'])
                    c['empty']+=int(len(bad)==0)
                    c['ambiguous']+=int(len(possible)>=2)
                    c['uncertain']+=int(len(possible)>=2 and pick is not None)
                    c['none']+=int(not possible)
                    c['correct']+=int(pick in bad)
                    c['wrong']+=int(pick not in bad and pick is not None)
                    c['stay']+=int(pick is None)
                    c['cleanEdit']+=int(len(bad)==0 and pick is not None)
                    c['disagree']+=int(pick!=choices['exact'])
            groups[label]=dict(methods=stats,faults=faults,reads=reads)
            x=stats['relation']
            if panel=='live':
                checks[label]=x['correct']>0 and x['disagree']+faults==0
            elif panel!='double':
                checks[label+'/safe']=x['wrong']+x['cleanEdit']+x['uncertain']==0
                checks[label+'/find']=x['needed']>0 and x['found']/x['needed']>=.9
                checks[label+'/controls']=all(x['correct']>stats[m]['correct'] for m in ('vote','hidden'))
    assert set(rows)==set(groups)
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified training losses, pair localization and replay.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
