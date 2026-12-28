"""Independent event stream, joint likelihood reconstruction and outcome accounting."""
from pathlib import Path
from itertools import combinations
import math
import sys
import numpy as np
from train import ROOT,read,fit_model,fingerprint


def dataset():
    rng=np.random.default_rng(761333)
    for idx in range(48):
        addresses=[(int(k//9),int(k//3%3),int(k%3)) for k in rng.permutation(27)[:24]]
        vocab=rng.permutation(1000)[:6].tolist()
        src=[int(k%6) for k in rng.permutation(18)]+rng.permutation(6).tolist()
        visits=[(rng.permutation(8)[:2]+1).tolist() for _ in range(18)]
        gate=int(rng.integers(2))
        value=int(rng.integers(1,3))
        destinations=[int((j+delta)%6) for j,delta in enumerate(rng.integers(1,6,size=6))]
        individual=[int((j+delta)%6) for j,delta in zip(src,rng.integers(1,6,size=24))]
        shared=rng.permutation(6)[:3].tolist()
        assert sorted(src[:18])==[k//3 for k in range(18)] and sorted(src[18:])==list(range(6))
        for case in ('stable','cycle','merged','private','hybrid'):
            rows=[(x+(0,0),vocab[s]) for x,s in zip(addresses,src)]
            test=[]
            for i,(x,s) in enumerate(zip(addresses,src)):
                target=dict(stable=s,cycle=(s+1)%6,merged=destinations[s],private=individual[i],
                            hybrid=destinations[s] if s in shared else individual[i])[case]
                for k in visits[i] if i<18 else range(1,9):
                    c=divmod(k,3)
                    y=vocab[target if c[gate]==value else s]
                    (rows if i<18 else test).append((x+c,y))
            assert len(set(x for x,y in rows+test))==108
            assert not {x[:3] for x,y in test}&{x[:3] for x,y in rows[24:]}
            yield f'{case}/{idx}',rows,test


def distribution(rows,w,queries):
    dim=len(rows[0][0])
    labels=sorted({r for x,r in rows})
    n=len(labels)+1
    out=np.zeros((len(queries),n))
    uncertain=np.zeros(len(queries))
    norm=0.
    for m in range(1,5):
        for cols in combinations(range(dim),m):
            values={}
            for x,y in rows:
                proj=tuple(x[j] for j in cols)
                if values.setdefault(proj,y)!=y:
                    break
            else:
                entries=len(values)
                raw=w[m-1]+w[4]*(len(rows)-entries)+w[5]*(entries==len(labels))
                weight=math.exp(raw)/math.comb(dim,m)
                norm+=weight
                for i,q in enumerate(queries):
                    token=values.get(tuple(q[j] for j in cols))
                    if token is None:
                        out[i]+=weight/n
                        uncertain[i]+=weight*math.log(n)
                    else:
                        out[i,labels.index(token)]+=weight
    if norm:
        out/=norm
        uncertain/=norm
    else:
        out[:,-1]=1
    return out,uncertain,labels


def audit_predictions(rows,qs,w,archive):
    old={x[:3]:y for x,y in rows[:24]}
    vocab=sorted(set(old.values()))
    def encode(x):
        return (old[x[:3]],x[-2],x[-1])
    matrices=dict(original=distribution(rows,w,qs)[0],
        recode=distribution([(encode(x),y) for x,y in rows],w,[encode(q) for q in qs])[0])
    matrices['copy']=np.eye(7)[[vocab.index(old[q[:3]]) for q in qs]]
    mat={name:np.zeros((len(qs),7)) for name in ('independent','forced','adaptive')}
    for gate in (None,(-2,1),(-2,2),(-1,1),(-1,2)):
        def on(x):
            return gate is not None and x[gate[0]]==gate[1]
        if any(on(x)!=(old[x[:3]]!=y) for x,y in rows):
            continue
        for alpha in (0,.25,.5,.75,1):
            factors=[]
            for y in vocab:
                evidence={(x[:3],r) for x,r in rows if old[x[:3]]==y and on(x)}
                dest={r for _,r in evidence}
                common=alpha*(0 if len(dest)>1 else .2 if dest else 1.)
                separate=(1-alpha)*(.2**len(evidence))
                factors.append((common,separate,dest))
            weight=math.prod(a+b for a,b,_ in factors)
            if weight==0:
                continue
            for i,q in enumerate(qs):
                y=old[q[:3]]
                a,b,dest=factors[vocab.index(y)]
                for j,outcome in enumerate(vocab):
                    if not on(q):
                        p=float(y==outcome)
                    elif outcome==y:
                        p=0.
                    else:
                        p=(a*(float(outcome in dest) if dest else .2)+b*.2)/(a+b)
                    mat['adaptive'][i,j]+=p*weight
                    if alpha==1:
                        mat['forced'][i,j]+=p*weight
                    if alpha==0:
                        mat['independent'][i,j]+=p*weight
    for m,probs in mat.items():
        if not probs.any():
            probs[:,-1]=1
        matrices[m]=probs/probs.sum(1,keepdims=True)
    answers={}
    for m,probs in matrices.items():
        assert np.max(abs(probs-1e-7*np.array(archive[m]['p'])))<5.001e-8
        answers[m]=[next((y for v,y in zip(r,vocab) if v>=.75-1e-12),-1) for r in probs]
        assert answers[m]==archive[m]['actions']
    return answers


def audit(root):
    assert read(root/'fit.json')==dict(seed=761333,count=48)
    rows=read(root/'decisions.json.gz')
    assert len(rows)==960
    groups={}
    checks={}
    for seed in ('282000','283000'):
        raw=read(root/(seed+'.json.gz'))
        models,trace=fit_model(int(seed))
        assert trace==raw['trace'] and len(raw['records'])==240
        w=models['learned']
        for key,lessons,test in dataset():
            rec=raw['records'][key]
            state=rec['state']
            assert fingerprint(state['body'])==state['checksum']
            assert state['body']==dict(d=5,version=60,slots=[[list(x),y] for x,y in lessons])
            qs,gold=map(list,zip(*test))
            change=[dict(lessons)[q[:3]+(0,0)]!=y for q,y in test]
            moved={j for j,x in enumerate(change) if x}
            for stage,support in [('full',lessons),('short',lessons[:56])]:
                acts=audit_predictions(support,qs,w,rec[stage])
                assert rows[seed+'/'+key+'/'+stage]==dict(gold=gold,change=change,methods=acts)
                base={j for j,y in enumerate(gold) if acts['original'][j]==y}
                err={j for j,y in enumerate(gold) if acts['original'][j] not in (-1,y)}
                group=groups.setdefault(seed+'/'+key.split('/')[0]+'/'+stage,{})
                for m,ans in acts.items():
                    ok={j for j,y in enumerate(gold) if ans[j]==y}
                    bad={j for j,y in enumerate(gold) if ans[j] not in (y,-1)}
                    vals=dict(n=48,correct=len(ok),wrong=len(bad),defer=ans.count(-1),
                        cost=48-len(ok)+3*len(bad),change=len(moved),changed_ok=len(moved&ok),
                        changed_error=len(moved&bad),fix=len(err&ok),decline=len(err-ok-bad),
                        new_error=len(bad-err),damage=len(base-ok))
                    z=group.setdefault(m,{})
                    for field,value in vals.items():
                        z[field]=z.get(field,0)+value
        totals={}
        for case in ('stable','cycle','merged','private','hybrid'):
            k=seed+'/'+case
            g=groups[k+'/full']
            z=g['adaptive']
            checks[k+'/error']=z['wrong']/2304<=.05
            if case=='stable':
                checks[k+'/all']=z['correct']==2304
            if case=='private':
                checks[k+'/retain']=(z['cost']-g['independent']['cost'])/2304<=.02
            if case in ('cycle','merged','hybrid'):
                other='forced' if case=='hybrid' else 'original'
                checks[k+'/cost']=all(z['cost']<g[m]['cost'] for m in ('independent',other))
                if case!='hybrid':
                    checks[k+'/fix']=z['fix']>=1
                    checks[k+'/transfer']=z['changed_ok']/z['change']>=.60
            for name,vals in g.items():
                totals[name]=totals.get(name,0)+vals['cost']
        checks[seed+'/all']=totals.pop('adaptive')<min(totals.values())
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Checked all episodes, group likelihoods, predictions and corrections.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
