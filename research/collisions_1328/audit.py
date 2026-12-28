"""Recreate held-out cases, count pairs and score decisions without the primary scorer."""
from pathlib import Path
from itertools import combinations
import math
import sys
import numpy as np
from train import ROOT,read,fit_model,fingerprint,batch


def cells(xs,ys):
    result=np.zeros((len(xs[0]),4),int)
    for (x,y),(l,r) in combinations(zip(xs,ys),2):
        for j in range(len(x)):
            result[j,2*int(x[j]!=l[j])+int(y!=r)]+=1
    return result


def check_batch():
    for mixed in (True,False):
        rng=np.random.default_rng(878)
        index=rng.random((96,243)).argsort()
        order=rng.random((96,5)).argsort()
        sizes=rng.integers(1,4,size=(96,1))
        table=rng.integers(6,size=(96,27))
        merge=rng.integers(2,size=(96,1))
        vocab=rng.random((96,27)).argsort()
        f,m,t=batch(np.random.default_rng(878),mixed)
        for i in range(96):
            cols=order[i,:sizes[i,0]]
            xs=[digits(k) for k in index[i,:17]]
            keys=[sum(x[j]*3**r for r,j in enumerate(cols)) for x in xs]
            ys=[int(vocab[i,table[i,k] if mixed and merge[i,0] else k]) for k in keys]
            assert len(set(xs))==17
            assert np.array_equal(f[i],np.log1p(cells(xs[:16],ys[:16]).astype(float)))
            assert np.array_equal(m[i],np.array(xs[:16])!=xs[-1])
            assert list(t[i])==[y==ys[-1] for y in ys[:16]]+[ys[-1] not in ys[:16]]


def digits(k):
    return tuple(int(k//3**j%3) for j in (4,3,2,1,0))


def dataset():
    rng=np.random.default_rng(761328)
    for task in range(48):
        axes=rng.permutation(5)
        vocab=rng.permutation(1000)
        table=rng.integers(6,size=27)
        xs=[digits(k) for k in rng.permutation(243)[:40]]
        assert len(set(xs))==40
        random=rng.integers(3,size=24)
        for case in ('unique','merged','override','duplicate','broken'):
            rows=[]
            keys=[]
            flags=[]
            for i,x in enumerate(xs):
                u,v,w,d=[x[j] for j in axes[:4]]
                k=(w*3+v)*3+u
                y=table[k] if case!='unique' else k
                special=case=='override' and u+d==0
                if special:
                    y=(y+1)%6
                keys.append((u,v,w,special))
                if case in ('duplicate','broken'):
                    x=x+(int(random[i-16]) if i>=16 and case=='broken' else u,)
                flags.append(special or (len(x)==6 and x[-1]!=u))
                rows.append((x,int(vocab[y])))
            yield f'{case}/{task}',rows[:16],rows[16:],keys,flags[16:]


def rebuild(models,examples,queries,z):
    d=len(queries[0])
    counts=cells(*zip(*examples))
    assert counts.tolist()==z['counts']
    vocab=sorted({y for x,y in examples})
    out=dict(silent=[-1]*len(queries),nearest=[])
    for q in queries:
        assert q not in dict(examples)
        distances=[(sum(i!=j for i,j in zip(x,q)),y) for x,y in examples]
        closest={y for n,y in distances if n==min(distances)[0]}
        out['nearest'].append(next(iter(closest)) if len(closest)==1 else -1)
    for name,strict in [('bijective',True),('function',False)]:
        valid=[]
        for size in range(1,5):
            for cols in combinations(range(d),size):
                if all((all(x[j]==l[j] for j in cols)==(y==r)) if strict else
                       (y==r or any(x[j]!=l[j] for j in cols))
                       for (x,y),(l,r) in combinations(examples,2)):
                    valid.append(cols)
            if valid:
                break
        out[name]=[]
        for q in queries:
            answers={next((y for x,y in examples if all(q[j]==x[j] for j in cols)),-1) for cols in valid}
            out[name].append(next(iter(answers)) if len(answers)==1 else -1)
    for model,(w,v,b) in models.items():
        strength=[]
        for numbers in counts:
            h=np.tanh(w.T@np.array([math.log1p(k) for k in numbers]+[1.]))
            strength.append(math.log1p(math.exp(float(v@h))))
        out[model]=[]
        saved=z['models'][model]
        for i,q in enumerate(queries):
            weights={y:0. for y in vocab}
            for x,y in examples:
                weights[y]+=math.exp(float(b[0])-sum(a for a,u,r in zip(strength,x,q) if u!=r))
            vals=np.array(list(weights.values())+[1.])
            vals/=vals.sum()
            assert np.max(abs(vals-np.array(saved['p'][i])*1e-7))<5.001e-8
            out[model].append(next((t for t,p in zip(vocab,vals) if p>=.75),-1))
        assert out[model]==saved['actions']
    return out


def audit(root):
    check_batch()
    assert read(root/'fit.json')==dict(seed=761328,count=48,n=16,q=24)
    rows=read(root/'decisions.json.gz')
    assert len(rows)==1440
    groups={}
    checks={}
    for seed in ('282000','283000'):
        raw=read(root/(seed+'.json.gz'))
        models,trace=fit_model(int(seed))
        assert trace==raw['trace'] and len(raw['records'])==240
        for key,lessons,test,keys,flags in dataset():
            case=key.split('/')[0]
            questions,gold=map(list,zip(*test))
            rec=raw['records'][key]
            snap=rec['snapshot']
            assert fingerprint(snap['body'])==snap['checksum']
            assert snap['body']==dict(d=len(questions[0]),version=17,slots=[[list(x),y] for x,y in lessons])
            for stage,examples in [('bad',[(lessons[0][0],1001)]+lessons[1:]),('clean',lessons),('remove',lessons[1:])]:
                out=rebuild(models,examples,questions,rec['stages'][stage])
                known=[y in {r for x,r in examples} for y in gold]
                covered=[k in keys[16-len(examples):16] for k in keys[16:]]
                assert rows[seed+'/'+key+'/'+stage]==dict(gold=gold,known=known,covered=covered,flag=flags,methods=out)
                group=groups.setdefault(seed+'/'+case+'/'+stage,{})
                for m,pred in out.items():
                    correct={i for i,p in enumerate(pred) if p==gold[i]}
                    wrong={i for i,p in enumerate(pred) if p!=-1 and p!=gold[i]}
                    marked={i for i,v in enumerate(flags) if v}
                    seen={i for i,v in enumerate(covered) if v}
                    vals=dict(n=24,known=sum(known),correct=len(correct),wrong=len(wrong),
                        missing_error=sum(not known[i] for i in wrong),defer=pred.count(-1),
                        cost=4*len(wrong)+pred.count(-1),covered=len(seen),covered_ok=len(seen&correct),
                        covered_error=len(seen&wrong),flag=len(marked),flag_ok=len(marked&correct),flag_error=len(marked&wrong))
                    z=group.setdefault(m,{})
                    for name,num in vals.items():
                        z[name]=z.get(name,0)+num
        for case in ('unique','merged','override','duplicate','broken'):
            k=seed+'/'+case
            g=groups[k+'/clean']
            main=g['mixed']
            checks[k+'/error']=main['wrong']/main['n']<=.05
            checks[k+'/acc']=main['covered_ok']/main['covered']>=.5
            checks[k+'/cost']=main['cost']<1152 and main['cost']<=g['function']['cost']
            if case=='merged':
                checks[k+'/improved']=all(main['cost']<g[m]['cost'] for m in ('original','wide'))
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Rebuilt training sample, test pairs, probabilities and response cost.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
