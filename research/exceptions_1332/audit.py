"""Independent dictionaries and scalar conditional entropies for matched conditional models."""
from pathlib import Path
from itertools import combinations
import math
import sys
import numpy as np
from train import ROOT,read,fit_model,fingerprint


def digits(k):
    return tuple(int(k//3**j%3) for j in (4,3,2,1,0))


def dataset(seed,count):
    rng=np.random.default_rng(seed)
    for task in range(count):
        axes=rng.permutation(5)
        vocab=rng.permutation(1000)
        table=rng.integers(6,size=27)
        xs=[digits(k) for k in rng.permutation(243)[:56]]
        assert len(set(xs))==56
        random=rng.integers(3,size=40)
        for case in ('merged','override','broken'):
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
            yield f'{case}/{task}',rows[:16],rows[16:32],rows[32:],keys,flags[16:]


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


def decoders(rows,qs,w):
    p,_,labels=distribution(rows,w,qs)
    d=len(rows[0][0])
    result={'original':p}
    outputs=labels+[-1]
    unseen=6-len(labels)
    # Sum each explanation's joint probability for evidence and each query outcome.
    mats={name:np.zeros_like(p) for name in ('plain','local','split')}
    for m in range(1,5):
        for cols in combinations(range(d),m):
            keys=[tuple(x[j] for j in cols) for x,y in rows]
            wanted=[tuple(q[j] for j in cols) for q in qs]
            gates=[None]+[(j,v) for j in set(range(d))-set(cols) for v in range(3)]
            for gate in gates:
                by_key={}
                for (x,y),k in zip(rows,keys):
                    side=int(gate is not None and x[gate[0]]==gate[1])
                    sides=by_key.setdefault(k,[None,None])
                    if sides[side] not in (None,y):
                        break
                    sides[side]=y
                else:
                    prior=1/math.comb(d,m)
                    if gate is not None:
                        prior/=len(gates)-1
                    for name,same in [('split',1/6),('local',.75)]:
                        weight=prior
                        different=(1-same)/5
                        for left,right in by_key.values():
                            weight/=6
                            if left is not None and right is not None:
                                weight*=same if left==right else different
                        for i,(q,k) in enumerate(zip(qs,wanted)):
                            side=int(gate is not None and q[gate[0]]==gate[1])
                            pair=by_key.get(k,(None,None))
                            if pair[side] is not None:
                                mats[name][i,labels.index(pair[side])]+=weight
                                if gate is None and name=='split':
                                    mats['plain'][i,labels.index(pair[side])]+=weight
                            else:
                                other=pair[1-side]
                                for j,y in enumerate(outputs):
                                    prob=1/6 if other is None else same if other==y else different
                                    inc=weight*prob*(unseen if y==-1 else 1)
                                    mats[name][i,j]+=inc
                                    if gate is None and name=='split':
                                        mats['plain'][i,j]+=inc
    for name,a in mats.items():
        if a.sum()==0:
            a[:,-1]=1
        result[name]=a/a.sum(axis=1,keepdims=True)
    return result,labels


def audit(root):
    fit=read(root/'fit.json')
    assert fit==dict(seed=761332,count=48,n=16,q=40,threshold=20000000)
    rows=read(root/'decisions.json.gz')
    assert len(rows)==576
    groups={}
    checks={}
    for seed in ('282000','283000'):
        raw=read(root/(seed+'.json.gz'))
        models,trace=fit_model(int(seed))
        assert trace==raw['trace'] and len(raw['records'])==144
        w=models['learned']
        for key,lessons,pool,test,_,flags in dataset(761332,48):
            rec=raw['records'][key]
            active=lessons.copy()
            chosen=[]
            highs=[]
            while len(chosen)<4:
                left=[i for i in range(16) if i not in chosen]
                p,cond,_=distribution(active,w,[pool[i][0] for i in left])
                scores=[-sum(v*math.log(v) for v in r if v>0)-c for r,c in zip(p,cond)]
                highs.append(max(0,round(max(scores)*1e8)))
                if highs[-1]<=20000000:
                    break
                idx=next(i for i,v in zip(left,scores) if max(scores)-v<=1e-10)
                chosen.append(idx)
                active.append(pool[idx])
            assert rec['order']==chosen and rec['highs']==highs
            state=rec['state']
            assert fingerprint(state['body'])==state['checksum']
            assert state['body']==dict(d=len(test[0][0]),version=len(active),slots=[[list(x),y] for x,y in active])
            qs,gold=map(list,zip(*test))
            special={j for j,v in enumerate(flags[16:]) if v}
            for stage,support in [('before',lessons),('after',active)]:
                asks=len(support)-16
                values,labels=decoders(support,qs,w)
                acts={}
                for m,mat in values.items():
                    saved=rec[stage][m]
                    assert np.max(abs(mat-np.array(saved['p'])*1e-7))<5.001e-8
                    acts[m]=[next((y for prob,y in zip(r,labels) if prob>=.75-1e-12),-1) for r in mat]
                    assert saved['actions']==acts[m]
                assert rows[seed+'/'+key+'/'+stage]==dict(gold=gold,flag=flags[16:],asks=asks,methods=acts)
                old={j for j,y in enumerate(gold) if acts['original'][j]==y}
                group=groups.setdefault(seed+'/'+key.split('/')[0]+'/'+stage,{})
                for m,ans in acts.items():
                    right={j for j,y in enumerate(gold) if ans[j]==y}
                    wrong={j for j,y in enumerate(gold) if ans[j]>=0 and ans[j]!=y}
                    loss=24-len(right)+3*len(wrong)
                    metrics=dict(n=24,correct=len(right),wrong=len(wrong),defer=ans.count(-1),
                        cost=loss,total=loss+asks,asks=asks,flag=len(special),flag_error=len(wrong&special),
                        flag_ok=len(right&special),repair=len(right-old),damage=len(old-right))
                    z=group.setdefault(m,{})
                    for k,num in metrics.items():
                        z[k]=z.get(k,0)+num
        diff=0
        for case in ('override','merged','broken'):
            k=seed+'/'+case
            g=groups[k+'/after']
            loc=g['local']
            prev=g['original']
            delta=loc['total']-prev['total']
            diff+=delta
            checks[k+'/error']=loc['wrong']/1152<=.05
            if case=='override':
                checks[k+'/correct']=loc['correct']>=prev['correct']
                checks[k+'/cost']=loc['total']<min(g[m]['total'] for m in ('plain','split','original'))
                checks[k+'/flag']=loc['flag_error']<=prev['flag_error']
            else:
                checks[k+'/retain']=delta/1152<=.02
        checks[seed+'/all']=diff<0
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Reconstructed stopping, conditional families and paired judgments.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
