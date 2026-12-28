"""Independent scalar verification. No training or scoring imports."""
from pathlib import Path
from math import exp,log1p,fsum,isclose,log
from collections import Counter,defaultdict
import hashlib
import sys
import gzip
import json

HERE=Path(__file__).resolve().parent
PRIMARY=['joint1','joint2']
OTHERS=['noCue','oneGate','shuffle']


def load(p):
    buf=p.read_bytes()
    return json.loads(gzip.decompress(buf) if p.suffix=='.gz' else buf)


def source(name,file):
    root=HERE.parent/name/'results'
    assert hashlib.sha256((root/file).read_bytes()).hexdigest()==load(root/'records.json')[file]
    return load(root/file)


def sample(train):
    folder='response_1267' if train else 'cycle_1268'
    for seed in ([282000] if train else [282000,283000]):
        for cue in [34,35]:
            data=source(folder,f'{seed}-c{cue}.json.gz')
            test=data['questions']
            for j,ep in enumerate(data['rows']):
                bank={}
                for step,e in enumerate(ep['steps'],1):
                    obs=e['read']
                    bank[4+e['item']]=e['receipt']
                    for k,target in enumerate(test[:4]):
                        indices=range(4+3*k,7+3*k)
                        seen=[bank[i] for i in indices if i in bank]
                        missing=set(range(4))-set(seen)
                        kind='incomplete' if len(seen)<3 else 'complete' if len(missing)==1 else 'conflict'
                        y=missing.pop() if kind=='complete' else None
                        bag=[]
                        for i in bank:
                            if sum(obs['coverage'][i])/2<=.99:
                                continue
                            bits=''.join(str(int(a==b)) for a,b in zip(test[i],target,strict=True))
                            code=int(str(int(target[2]==35))+bits,2)
                            bag.append((code,obs['score'][i]))
                        yield f'{seed}-{cue}-{j}-{step:02}-{k}',bag,y,kind


def infer(bag,theta,name,rotate=False,flat=False):
    u,v=map(lambda x:log1p(exp(x)),theta[16:18])
    x=[0.]*4
    for relation,(a,b) in bag:
        index=relation
        if name=='noCue':
            index&=7
        if name=='oneGate':
            index=0
        gate=1/(1+exp(-theta[index]))
        p=[1.]*4 if flat else [exp(u*j+v*k) for j,k in zip(a,b,strict=True)]
        if rotate:
            p=p[3:]+p[:3]
        scale=gate/fsum(p)
        for i,t in enumerate(p):
            x[i]+=scale*t
    const,d,e,f,g=theta[18:]
    common=const+f*sum(x)+g*sum(t*t for t in x)
    logits=[0.]+[common+d*t+e*t*t for t in x]
    winner=logits.index(max(logits))
    top=sorted(logits)
    return (winner-1-int(rotate))%4 if winner else None,top[-1]-top[-2],logits


def audit(root):
    fit=load(root/'fit.json')
    report=load(root/'score.json')
    preds=load(root/'decisions.json.gz')
    models=fit['models']
    assert set(models)==set(PRIMARY+OTHERS)
    gradient=fit['gradient']
    assert max(abs(a-b) for a,b in zip(gradient['analytic'],gradient['numeric'],strict=True))==gradient['gap']<=1e-6
    examples=list(sample(True))
    assert len(examples)==1152
    counts=Counter(index for _,bag,_,_ in examples for index,_ in bag)
    assert fit['counts']==[counts[i] for i in range(16)]
    import numpy as np
    train_y=[0 if y is None else y+1 for _,_,y,_ in examples]
    for name,model in models.items():
        targets=np.random.default_rng(126903).permutation(train_y) if name=='shuffle' else train_y
        loss=0.
        correct=0
        assert len(model['weights'])==23
        for (_,bag,_,_),label in zip(examples,targets,strict=True):
            _,_,z=infer(bag,model['weights'],name)
            correct+=z.index(max(z))==label
            loss+=log(fsum(exp(a) for a in z))-z[label]
        last=model['curve']['320']
        assert correct==last['right'] and isclose(loss/len(targets),last['loss'],abs_tol=1e-10)
    reference=source('cycle_1268','decisions.json.gz')
    groups=defaultdict(lambda:defaultdict(Counter))
    errors={}
    seen=set()
    for key,bag,y,kind in sample(False):
        assert key not in seen
        seen.add(key)
        a,b,j,t,k=key.split('-')
        ref=reference[key[:-2]]['answers'][int(k)]
        r=preds[key]
        assert (r['reference'],r['gold'],r['kind'])==(ref,y,kind)
        out={'abstain':None}
        for m in PRIMARY+OTHERS:
            w=models[m]['weights']
            out[m],gap,_=infer(bag,w,m)
            if m in PRIMARY:
                assert isclose(gap,r['margin'][m],abs_tol=1e-10)
                out[m+'Reverse']=infer(bag[::-1],w,m)[0]
                out[m+'Rotate']=infer(bag,w,m,rotate=True)[0]
                out[m+'Flat']=infer(bag,w,m,flat=True)[0]
                if len({y,ref,out[m],out[m+'Reverse'],out[m+'Rotate']})!=1:
                    errors.setdefault(key,[]).append(m)
        assert out==r['pred'],key
        out['reference']=ref
        for name,val in out.items():
            for group in ['all',a,'first'+b,'task'+('35' if int(k)%2 else '34'),kind,'teach' if int(t)<13 else 'revise']:
                v=groups[group][name]
                v['n']+=1
                v['right']+=val==y
                v['diff']+=val!=ref
                v['answer']+=val is not None
                v['miss']+=val is None and y is not None
                v['wrong']+=val is not None and val!=y
                v['reverse']+=name in PRIMARY and out[name+'Reverse']!=val
                v['rotate']+=name in PRIMARY and out[name+'Rotate']!=val
    assert len(seen)==2560 and seen==set(preds)
    checks={}
    for name in PRIMARY:
        for a in ['282000','283000']:
            g=groups[a]
            checks[name+'-'+a]=not any(key.startswith(a+'-') and name in m for key,m in errors.items()) and max(
                g[k]['right'] for k in OTHERS+['abstain',name+'Flat'])<g[name]['right']
    assert report==dict(groups=groups,checks=checks,keep=all(checks.values()),errors=errors)
    print('Verified training scores, test predictions, controls and criteria independently.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'results')
