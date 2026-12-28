"""Reconstruct observations independently of the vectorized training and scoring code."""
from pathlib import Path
from math import exp,fsum,log1p,isclose
from collections import Counter,defaultdict
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from reader_1269.audit import load,sample,source,infer

NAMES=['hard1','hard2','soft1','soft2']
BASE=['full','count','square','random']


def readout(w,items,hard,rotate=0,flat=False):
    v=[0.]*4
    alpha,beta=[log1p(exp(t)) for t in w[16:18]]
    for k,(a,b) in items:
        gate=1/(1+exp(-w[k]))
        prob=[1.]*4 if flat else [exp(alpha*j+beta*l) for j,l in zip(a,b,strict=True)]
        if rotate:
            prob=[prob[-1]]+prob[:-1]
        if hard:
            if gate>.5:
                v[prob.index(max(prob))]+=1
        else:
            for j,t in enumerate(prob):
                v[j]+=t*gate/fsum(prob)
    pick=max(range(4),key=lambda j:w[19]*v[j]+w[20]*v[j]**2)
    return [1.,fsum(v),fsum(t*t for t in v)],(pick-rotate)%4


def dot(a,b):
    return fsum(x*y for x,y in zip(a,b,strict=True))


def verify_fit(model,w,hard,examples):
    assert set(model)==set(BASE)
    training=[(*readout(w,b,hard),y) for _,b,y,_ in examples]
    for name,obj in model.items():
        coef=obj['coef']
        assert len(coef)==3 and len(obj['loss'])==25
        target=[int(y is not None) for _,_,y in training]
        if name=='random':
            target=np.random.default_rng(127101).permutation(target)
        g=[0.]*3
        loss=0.
        miss=wrong=0
        for (v,p,y),bit in zip(training,target,strict=True):
            x=v.copy()
            if name in ('count','square'):
                i=2 if name=='count' else 1
                assert coef[i]==0
                x[i]=0.
            z=dot(x,coef)
            miss+=int(z<=0 and y is not None)
            wrong+=int(z>0 and y!=p)
            loss+=log1p(exp(z))-bit*z
            for i in range(3):
                g[i]+=x[i]*(1/(1+exp(-z))-bit)
        assert (miss,wrong)==(obj['miss'],obj['wrong'])
        assert isclose(loss/len(training)+dot(coef,coef)*.00005,obj['loss'][-1],abs_tol=1e-10)
        for i in range(3):
            value=g[i]/len(training)+coef[i]*.0001
            assert abs(value)<1e-8 and abs(value-obj['gradient'][i])<1e-10


def audit(root):
    fit=load(root/'fit.json')
    assert set(fit)==set(NAMES)
    doc=load(root/'score.json')
    answers=load(root/'decisions.json.gz')
    prior=load(HERE.parent/'reader_1269/results/fit.json')['models']
    reference=source('cycle_1268','decisions.json.gz')
    old=list(sample(True))
    test=list(sample(False))
    assert len(old)==1152 and len(test)==len(answers)==2560
    assert set(answers)=={k for k,*_ in test}
    checks={}
    errors={}
    groups={}
    for m in NAMES:
        w=prior['joint'+m[-1]]['weights']
        hard=m[:4]=='hard'
        verify_fit(fit[m],w,hard,old)
        data=groups[m]=defaultdict(lambda:defaultdict(Counter))
        for k,bag,y,kind in test:
            row=answers[k]
            ref=reference[k[:-2]]['answers'][int(k[-1])]
            assert (row['reference'],row['gold'],row['kind'])==(ref,y,kind)
            x,p=readout(w,bag,hard)
            z=dot(x,fit[m]['full']['coef'])
            assert abs(z-row[m]['logit'])<1e-9
            out={a:p if dot(x,fit[m][a]['coef'])>0 else None for a in BASE}
            for label,items,r,flat in [('reverse',bag[::-1],0,False),('rotate',bag,1,False),('flat',bag,0,True)]:
                vec,top=readout(w,items,hard,r,flat)
                out[label]=top if dot(vec,fit[m]['full']['coef'])>0 else None
            out['joint']=infer(bag,w,'joint')[0]
            out['abstain']=None
            assert out=={a:b for a,b in row[m].items() if a!='logit'},(k,m)
            out['reference']=ref
            if any(out[a]!=y for a in ['reference','full','rotate','reverse']):
                errors.setdefault(m,[]).append(k)
            for name,choice in out.items():
                for group in ('all',k[:6],kind):
                    v=data[group][name]
                    v['n']+=1
                    v['right']+=choice==y
                    v['miss']+=choice is None and y is not None
                    v['wrong']+=choice is not None and choice!=y
                    v['fixed']+=choice==y and out['joint']!=y
                    v['lost']+=choice!=y and out['joint']==y
                    v['changed']+=choice!=out['full']
        for seed in ('282000','283000'):
            ctrl=['joint','count','square','random','flat','abstain']
            checks[m+'-'+seed]=not any(k.startswith(seed) for k in errors.get(m,[])) and max(
                data[seed][a]['right'] for a in ctrl)<data[seed]['full']['right']==1280
    keep={a:all(checks[a+n+'-'+s] for n in ('1','2') for s in ('282000','283000')) for a in ('hard','soft')}
    assert doc==dict(checks=checks,groups=groups,errors=errors,keep=keep)
    print('Verified final gradients, predictions, interventions and verdicts.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'results')
