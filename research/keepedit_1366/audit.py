"""Replay the intervention schedule and check raw measurements independently."""
from pathlib import Path
import sys
import numpy as np
from train import ROOT,read
MODES=['ref','noop','restore','local','subtract','replay','full']


def verify(step,j,target,pos,old,ref):
    n=len(target)
    r=step['reads'][j]
    def best(x):
        return [max(range(4),key=lambda k:a[k]+b[k]) for a,b in x['score']]
    p=best(r)
    assert len(p)==8
    other=ref['reads'][j]
    err={k for k,v in enumerate(target) if p[k]!=v}
    bad=int(p[:n]!=r['reverse'][:n] or r['scoreGap']>1e-6 or r['coverGap']>1e-6)
    bad+=sum(sum(c)<=.99*len(c) for c in r['coverage'][:n])
    if 'stats' in step:
        assert set(step['stats'][j])=={'m2.','m4.'}
        for stat in step['stats'][j].values():
            bad+=int(stat['rank']!=n or max(stat['spill'],stat['current'])>1e-6)
    def gap(ix):
        return max((abs(r['score'][l][a][b]-other['score'][l][a][b]) for l in ix
                    for a in range(2) for b in range(4)),default=0.)
    a,b,_=pos
    return dict(faults=bad,errors=len(err),a=int(a in err),b=int(b in err),old=int(b<n and p[b]==old[b]),
                slots=n,known=gap(range(n)),unseen=gap(range(n,8)),
                flips=sum(u!=v for u,v in zip(p[n:],best(other)[n:])),
                equal=int(step['after'][j]==ref['after'][j]))


def audit(root):
    fit=read(root/'fit.json')
    rows=read(root/'decisions.json.gz')
    slots=[[[18,26,34],[18,26,35],[19,26,34],[17,26,34],[16,26,34],[18,24,35],[18,27,35],[18,25,35]],
           [[19,24,34],[19,24,35],[16,24,34],[18,24,34],[17,24,34],[19,26,35],[19,25,35],[19,27,35]]]
    groups={}
    checks={}
    for turn,key in enumerate(('282000','283000')):
        data=read(root/(key+'.json.gz'))
        assert data['items']==slots[turn][::1-2*turn] and data['seed']==int(key)
        rng=np.random.default_rng(3761660+1000000*turn)
        assert data['first']==data['fresh'] and len(data['first'])==6
        assert len(rows[key])==len(fit[key])==8 and len(data['ref'])==4
        assert set(data['trials'])==set(MODES[1:])
        assert sum(data['sizes'].values())==data['bytes']==131072
        assert sum(v for k,v in data['sizes'].items() if k.endswith('.F2'))==32768
        sr=data['sources']
        assert set(sr['delta'])=={'m2.F2','m4.F2'}
        for m,z in data['trials'].items():
            assert len(z['steps'])==4 and set(z['source'])==set(data['sizes'])
            for k,h in z['source'].items():
                if m=='subtract' and k in sr['delta']:
                    continue
                before=m=='full' or (m in ('restore','replay') and k in sr['delta'])
                assert h==sr['first' if before else 'both'][k]
        totals={m:[] for m in MODES+['pre']}
        for j,p in enumerate(fit[key]):
            first=rng.integers(0,4,6).tolist()
            a,b,c=pos=rng.choice(6,size=3,replace=False).tolist()
            new=[(first[q]+x)%4 for q,x in zip(pos,rng.integers(1,4,3).tolist())]
            extra=rng.integers(0,4,2).tolist()
            assert p==dict(first=first,pos=pos,new=new,extra=extra)
            def event(step,loc,value,prior):
                assert step['destinations'][j]==loc and step['values'][j]==value
                if prior is not None:
                    assert step['before'][j]==prior
                return step['after'][j]
            prev=None
            goals=[]
            pre=[]
            for k,step in enumerate(data['first']+[data['a'],data['b']]):
                q,v=(k,first[k]) if k<6 else (pos[k-6],new[k-6])
                prev=event(step,q,v,prev)
                if k<6:
                    goals.append(v)
                else:
                    goals[q]=v
                pre.append(verify(step,j,goals,pos,first,step))
            assert pre==rows[key][j]['before']
            totals['pre']+=pre
            original=data['first'][-1]['after'][j]
            for m in MODES:
                seq=data['ref'] if m=='ref' else data['trials'][m]['steps']
                cases=[]
                for i,step in enumerate(seq):
                    if i==0:
                        if m in ('ref','full','replay'):
                            event(step,b,new[1],None if m=='replay' else original)
                        elif m=='local':
                            event(step,a,first[a],prev)
                        else:
                            assert 'stats' not in step
                            if m=='noop':
                                assert step['after'][j]==prev
                    else:
                        q,v=[(6,extra[0]),(7,extra[1]),(c,new[2])][i-1]
                        event(step,q,v,seq[i-1]['after'][j])
                    desired=first+extra[:min(i,2)]
                    desired[b]=new[1]
                    if i==3:
                        desired[c]=new[2]
                    cases.append(verify(step,j,desired,pos,first,data['ref'][i]))
                assert cases==rows[key][j]['cases'][m]
                totals[m]+=cases
        g={}
        for m,cases in totals.items():
            g[m]={k:(max if k in ['known','unseen'] else sum)(r[k] for r in cases) for k in cases[0]}
        pre=g.pop('pre')
        groups[key]=dict(pre=pre,methods=g)
        checks[key+'/pre']=not any(r[k] for r in [pre,g['ref']] for k in ('errors','faults'))
        checks[key+'/full']=all(r['equal'] and not (r['errors'] or r['faults']) for r in totals['full'])
        checks[key+'/replay']=all(not (r['errors'] or r['faults']) and r['known']<=1e-5 for r in totals['replay'])
        checks[key+'/retention']=g['restore']['b']>g['replay']['b']
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified sources, independent history and selective reversals.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
