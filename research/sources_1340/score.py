"""Measure reliability transfer, selective answering and local effects."""
from pathlib import Path
import sys
import time
from train import (ROOT,read,save,digest,SEEDS,fingerprint,np,MAIN,CASES,ARMS,
                   tasks,learn,advance,infer)


def evaluate(fit,root=ROOT/'results'):
    cases=dict(tasks(fit))
    rows={}
    for seed in map(str,SEEDS):
        raw=read(root/(seed+'.json.gz'))
        theta=learn(int(seed))
        assert theta==raw['theta']
        before,s=advance(cases['steady']['obs'][:12],theta)
        assert s==raw['state'] and fingerprint(s)==raw['checksum']
        rec={}
        for case,d in cases.items():
            after,end=advance(d['obs'][12:],theta,raw['state'])
            assert fingerprint(end)==raw['records'][case]['end']
            curves={m:np.concatenate([before[m],after[m]]) for m in before}
            rec[case]={m:a.tolist() for m,a in infer(d,curves).items()}
            assert rec[case][MAIN]==raw['records'][case]['actions']
        rows[seed]=dict(theta=theta,records=rec)
    return rows


def counts(a,y,mask):
    n=int(mask.sum())
    right=int(((a==y)&mask).sum())
    skip=int(((a<0)&mask).sum())
    wrong=n-right-skip
    return dict(n=n,right=right,wrong=wrong,skip=skip,cost=4*wrong+skip)


def score(rows,fit):
    cases=dict(tasks(fit))
    groups={}
    checks={}
    effects={}
    periods=np.arange(24)[:,None,None]
    for seed,z in rows.items():
        hi,lo,rate=z['theta']
        checks[seed+'/fit']=abs(hi-.9)<=.04 and abs(lo-.2)<=.04 and abs(rate-.04)<=.015
        for case,d in cases.items():
            key=seed+'/'+case
            y=d['y']
            masks={str(i+1):periods==i for i in range(24)}
            masks.update(late=periods>=12)
            for k,v in [('early',periods<12),('onset',(periods>=12)&(periods<16)),('end',periods>=16)]:
                masks[k]=v&d['affected']
            acts={m:np.asarray(a)[...,0] for m,a in z['records'][case].items()}
            for tag,mask in masks.items():
                groups[key+'/'+tag]={m:counts(a,y,np.broadcast_to(mask,y.shape)) for m,a in acts.items()}
            g=groups[key+'/late']
            r=g[MAIN]
            checks[key+'/cost']=r['cost']<min(r['n'],g['one']['cost'],g['pooled']['cost'])
            checks[key+'/known']=100*r['cost']<=105*g['known']['cost']
            checks[key+'/risk']=10*r['wrong']<=r['n'] and 2*r['skip']<=r['n']
            if case=='change':
                g=groups[key+'/end']
                checks[key+'/end']=g[MAIN]['cost']<g['separate']['cost']
            if case!='steady':
                ref='steady' if case=='change' else 'change'
                mask=(periods>=12)&d['affected' if case=='change' else 'withdrawn']
                a=np.asarray(z['records'][ref][MAIN])
                b=np.asarray(z['records'][case][MAIN])
                aa,bb=a[...,0],b[...,0]
                effects[key]=dict(n=int(mask.sum()),outside=int((~mask&(a!=b).any(-1)).sum()),
                    changed=int((mask&(aa!=bb)).sum()),
                    repaired=int((mask&(aa!=y)&(aa>=0)&(bb==y)).sum()),
                    damaged=int((mask&(aa==y)&(bb>=0)&(bb!=y)).sum()),
                    new_wrong=int((mask&((aa==y)|(aa<0))&(bb>=0)&(bb!=y)).sum()))
                checks[key+'/local']=effects[key]['outside']==0
    return dict(groups=groups,checks=checks,effects=effects,keep=all(checks.values()))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    start=time.perf_counter_ns()
    model=read((Path(sys.argv[2]) if len(sys.argv)>1 else ROOT/'results')/'fit.json')
    rows=evaluate(model,Path(sys.argv[2]) if len(sys.argv)>1 else ROOT/'results')
    doc=score(rows,model)
    duration=time.perf_counter_ns()-start
    if len(sys.argv)==1:
        root=ROOT/'results'
        assert rows==read(root/'decisions.json.gz') and doc==read(root/'score.json')
        assert all(digest(root/k)==v for k,v in read(root/'records.json').items())
    else:
        root=Path(sys.argv[1])
        save(root,'decisions.json.gz',rows)
        save(root,'score.json',doc)
        save(root,'score-time.json',dict(ns=duration))
    print('Checked response transfer',doc['keep'])
