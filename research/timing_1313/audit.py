"""Check timing interventions, conditional label means, outputs and score independently."""
from pathlib import Path
import sys
from itertools import product
import numpy as np
from train import ROOT,read,fit_model,draw,samples


def action(x):
    return 0 if x<=.2 else 1 if x>=.8 else -1


def explain(value,start,kind):
    observed=[value]*11
    truth=observed.copy()
    for step in range(start,11):
        if kind==3:
            truth[step]=observed[step]=1-value
        elif step<start+kind:
            observed[step]=1-value
    return observed,dict(next=observed[1:10],future=observed[2:11],latent=truth[:9])


def review_training(seed):
    rng=np.random.default_rng(seed)
    rng.normal(0,.15,size=(14,12))
    rng.normal(0,.15,size=13)
    for _ in range(600):
        raw=draw(rng)
        for offset in (0,2):
            x,ys=samples(raw,offset)
            for i,(initial,start,kind) in enumerate(zip(*[v.tolist() for v in raw])):
                bits,targets=explain(initial,start+offset,kind)
                assert bits[:9]==x[:,i].tolist()
                for name,v in targets.items():
                    assert v==ys[name][:,i].tolist()


def means(value,offset,name):
    data=[explain(value,x+offset,y) for x,y in product(range(3,7),range(4))]
    result=[]
    for i in range(9):
        possible=[y[name][i] for x,y in data if x[:i+1]==[value]*(i+1)]
        result.append(sum(possible)/len(possible))
    return result


def tally(values):
    bad=skip=hit=0
    for x,y in values:
        if x==-1:
            skip+=1
        elif x==y:
            hit+=1
        else:
            bad+=1
    return dict(correct=hit,wrong=bad,defer=skip,cost=skip+4*bad)


def verify(fit,data,key,params,observed):
    w,v=params
    s,name=key.split('/')
    pred={}
    diff=[]
    mismatches=0
    for case,seq in fit.items():
        h=np.zeros(12)
        out=[]
        for b in seq:
            h=np.tanh(w[:12].T@h+w[12]*(1 if b else -1)+w[13])
            z=float(v[:-1]@h+v[-1])
            out.append(float(.5+.5*np.tanh(z/2)))
        stored=data['records'][key][case]
        assert np.allclose(out,stored,atol=1e-9,rtol=0)
        pred[case]=list(map(action,out))
        if case in ('0','1'):
            for i,ref in enumerate(data['ref'][case]):
                mismatches+=int(action(ref)!=pred[case][i])
                diff.append(abs(stored[i]-ref))
    exact={}
    times=[]
    theory=[]
    stable=[]
    tail=[]
    for b in (0,1):
        mean=means(b,int(s),name)
        assert mean==data['conditional'][key+'/'+str(b)]
        exact[str(b)]=list(map(action,mean))
        for r,y in enumerate(pred[str(b)],1):
            stable.append((y,b))
            if r>9:
                tail.append((y,b))
            elif y<0:
                times.append(r)
        theory.extend(i+1 for i,a in enumerate(exact[str(b)]) if a==-1)
    assert observed==dict(pred=pred,gap=max(diff),mismatch=mismatches,means=exact)
    runs={}
    for start in (6,9,16,30):
        parts={m:[] for m in ('amb','change','burst')}
        control=[]
        for b in (0,1):
            codes=[f'{b}/{start}/{k}' for k in ('change','burst')]
            assert data['records'][key][codes[0]][:start+1]==data['records'][key][codes[1]][:start+1]
            for case in codes:
                path=case.split('/')[-1]
                label=b if path=='burst' else 1-b
                bits=fit[case]
                assert len(bits)==start+6 and bits[:start-1]==[b]*(start-1)
                assert bits[start-1:]==[1-b]*2+[label]*5
                for i in range(start-1,start+6):
                    parts['amb' if i<=start else path].append((pred[case][i],label))
                    tri=set(bits[i-2:i+1])
                    control.append((min(tri) if len(tri)==1 else -1,label))
        assert tally(control)['cost']==12
        stats={k:tally(a) for k,a in parts.items()}
        stats['cost']=sum(v['cost'] for v in stats.values())
        runs[str(start)]=stats
    return dict(stable=tally(stable),outside=tally(tail),when=sorted(times),theory=sorted(theory),
                center=sum(times)/len(times) if times else None,runs=runs)


def audit(root):
    fit=read(root/'fit.json')
    doc=read(root/'score.json')
    rows=read(root/'decisions.json.gz')
    assert len(fit)==18 and len(rows)==12 and all(fit[str(i)]==[i]*36 for i in (0,1))
    groups={}
    checks={}
    folder=ROOT.parent/'subsequent_1312/results'
    for seed in ('282000','283000'):
        data=read(root/(seed+'.json.gz'))
        old=read(folder/(seed+'.json.gz'))['rows']['12/random/steady']['separate']
        initial=read(folder/'fit.json')['12']['initial']
        assert all(len(data['ref'][str(b)])==12 for b in (0,1))
        for i,seq in enumerate(old):
            for j,b in enumerate(initial[i]):
                assert max(abs(r[j]-v) for r,v in zip(seq,data['ref'][str(b)]))<1e-9
        review_training(int(seed))
        params,trace=fit_model(int(seed))
        assert trace==data['trace']
        for key,model in params.items():
            tag=seed+'/'+key
            g=verify(fit,data,key,model,rows[tag])
            groups[tag]=g
            if key.endswith('/future'):
                checks[tag+'/stable']=g['stable']['wrong']==0 and g['stable']['correct']>=69
                for onset,r in g['runs'].items():
                    checks[tag+'/'+onset]=r['amb']['defer']==8 and min(r['burst']['correct'],r['change']['correct'])>=9 and r['cost']<13
        checks[seed+'/reference']=not rows[seed+'/0/next']['mismatch']
        a,b=[groups[seed+'/'+v+'/next']['when'] for v in ('0','2')]
        checks[seed+'/delay']=bool(a and b and sum(b)*len(a)>=(sum(a)+len(a))*len(b))
    assert doc==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified supervision, fixed streams, shifted windows, baselines and all outcomes.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
