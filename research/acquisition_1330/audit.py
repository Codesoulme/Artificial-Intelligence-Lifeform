"""Independent dictionaries and scalar conditional entropies for every selection."""
from pathlib import Path
from itertools import combinations
import math
import sys
import numpy as np
from train import ROOT,read,fit_model,fingerprint


def digits(k):
    return tuple(int(k//3**j%3) for j in (4,3,2,1,0))


def dataset():
    rng=np.random.default_rng(761330)
    for task in range(48):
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


def verify(rows,w,queries,saved):
    p,_,labels=distribution(rows,w,queries)
    assert np.max(abs(p-np.array(saved['p'])*1e-7))<5.001e-8
    acts=[next((y for prob,y in zip(row,labels) if prob>=.75-1e-12),-1) for row in p]
    assert saved['actions']==acts
    return acts


def audit(root):
    assert read(root/'fit.json')==dict(seed=761330,count=48,n=16,q=40)
    rows=read(root/'decisions.json.gz')
    assert len(rows)==288
    groups={}
    checks={}
    for seed in ('282000','283000'):
        data=read(root/(seed+'.json.gz'))
        models,trace=fit_model(int(seed))
        assert trace==data['trace'] and len(data['records'])==144
        w=models['learned']
        for key,lessons,candidates,test,keys,flags in dataset():
            assert len(set(x for x,y in lessons+candidates+test))==56
            rec=data['records'][key]
            qs,gold=map(list,zip(*test))
            base=verify(lessons,w,qs,rec['start'])
            seen=[k in set(keys[:16]) for k in keys[32:]]
            item=dict(gold=gold,initial=base,seen=seen,flag=flags[16:],arms={})
            for arm in ('random','entropy','info'):
                z=rec[arm]
                active=lessons.copy()
                chosen=[]
                for step in range(4):
                    left=[i for i in range(16) if i not in chosen]
                    if arm=='random':
                        idx=left[0]
                    else:
                        p,cond,_=distribution(active,w,[candidates[i][0] for i in left])
                        scores=[-sum(v*math.log(v) for v in row if v>0)-(c if arm=='info' else 0)
                                for row,c in zip(p,cond)]
                        idx=next(i for i,s in zip(left,scores) if max(scores)-s<=1e-10)
                    assert idx==z['order'][step]
                    chosen.append(idx)
                    active.append(candidates[idx])
                    if len(chosen) in (2,4):
                        actions=verify(active,w,qs,z['path'][str(step+1)])
                        picked=sum(flags[i] for i in chosen)
                        item['arms'][arm+str(step+1)]=dict(actions=actions,picked=picked)
                state=z['state']
                assert fingerprint(state['body'])==state['checksum']
                assert state['body']==dict(d=len(qs[0]),version=20,slots=[[list(x),y] for x,y in active])
            assert rows[seed+'/'+key]==item
            group=groups.setdefault(seed+'/'+key.split('/')[0],{})
            before={j for j,y in enumerate(gold) if base[j]==y}
            special={j for j,x in enumerate(flags[16:]) if x}
            familiar={j for j,x in enumerate(seen) if x}
            for m,v in dict(start=dict(actions=base,picked=0),**item['arms']).items():
                ans=v['actions']
                right={j for j,y in enumerate(gold) if ans[j]==y}
                wrong={j for j,y in enumerate(gold) if ans[j]>=0 and ans[j]!=y}
                loss=24-len(right)+3*len(wrong)
                metrics=dict(n=24,correct=len(right),wrong=len(wrong),defer=ans.count(-1),
                    cost=loss,total=loss+(0 if m=='start' else int(m[-1])),picked=v['picked'],
                    flag=len(special),flag_ok=len(right&special),flag_error=len(wrong&special),
                    seen=len(familiar),seen_ok=len(familiar&right),repair=len(right-before),damage=len(before-right))
                z=group.setdefault(m,{})
                for k,num in metrics.items():
                    z[k]=z.get(k,0)+num
        these=[(k,g) for k,g in groups.items() if k.startswith(seed+'/')]
        for k,g in these:
            checks[k+'/error']=g['info4']['wrong']/1152<=.05
            checks[k+'/cost']=g['random4']['cost']>=g['info4']['cost']
        totals={name:sum(g[name]['cost'] for _,g in these) for name in ('start','info4','random4','entropy4')}
        checks[seed+'/selection']=all(totals['info4']<totals[k] for k in ('random4','entropy4'))
        checks[seed+'/net']=totals['info4']+576<totals['start']
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified every question choice, probability, restored example and decision.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
