"""Compare decisions by conditional and realized costs on the same prefixes."""
from pathlib import Path
import time
import sys
from train import read,save,digest,ROOT,SEEDS,MAIN,NAMES,CASES,np


def posterior(a,b,rate,copy):
    seen=[a] if copy else [a,b]
    post=[]
    for i in range(len(a)):
        weights=[]
        for y in (0,1):
            total=0.
            for old in (0,1):
                w=(.5 if old==0 else 0.) if i==0 else post[-1][old]*(rate if old!=y else 1-rate)
                for source in seen:
                    error=4/29 if i==0 else np.where(source[i-1]^old,.5,.08)
                    w=w*np.where(source[i]^y,error,1-error)
                total=total+w
            weights.append(total)
        dist=np.array(weights)
        post.append(dist/dist.sum(axis=0))
    return np.asarray(post)[:,1]


def decide(p):
    return np.where(p<=.25,0,np.where(p>=.75,1,-1))


def evaluate(fit,root=ROOT/'results'):
    rows={}
    for seed in map(str,SEEDS):
        data=read(root/(seed+'.json.gz'))['records']
        for case,r in CASES.items():
            a,b=(np.array(fit[case][k]) for k in ('a','b'))
            ref=posterior(a,b,r,case=='copy')
            acts={m:decide(np.asarray(data[case][m])).tolist() for m in NAMES}
            acts.update(exact=decide(ref).tolist(),last=a.tolist(),agree=np.where(a==b,a,-1).tolist())
            rows[seed+'/'+case]=dict(acts=acts,posterior=ref.tolist())
    return rows


def measure(y,v,p):
    wrong=int(((y!=v)&(v>=0)).sum())
    defer=int((v<0).sum())
    risk=np.where(v<0,1,np.where(v==0,4*p,4*(1-p)))
    return dict(total=y.size,correct=y.size-wrong-defer,wrong=wrong,defer=defer,
                cost=4*wrong+defer,risk=round(float(risk.sum()),6))


def score(rows,fit):
    groups={}
    checks={}
    for key,row in rows.items():
        case=key.split('/')[1]
        y=np.array(fit[case]['truth'])
        p=np.array(row['posterior'])
        first=np.zeros_like(y,bool)
        first[1:]=y[1:]!=y[:-1]
        stable=np.zeros_like(first)
        stable[7:]=np.all(np.lib.stride_tricks.sliding_window_view(y,8,axis=0)==y[7:,:,None],axis=-1)
        masks=dict(all=first|~first,late=np.indices(y.shape)[0]>=24,change=first,stable=stable)
        g=groups[key]={}
        for m,act in row['acts'].items():
            g[m]={name:measure(y[q],np.asarray(act)[q],p[q]) for name,q in masks.items()}
        def risk(m,part='all'):
            return g[m][part]['risk']
        if case=='copy':
            checks[key+'/copy']=risk(MAIN)<=risk('last')
        else:
            checks[key+'/learn']=risk(MAIN)<min(risk('pool'),risk('direct'))
            checks[key+'/gap']=2*risk(MAIN)<=risk('agree')+risk('exact')
            checks[key+'/late']=risk(MAIN,'late')<risk('agree','late')
    return dict(groups=groups,checks=checks,keep=all(checks.values()))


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
