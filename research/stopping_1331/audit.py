"""Independent dictionaries and scalar conditional entropies for calibration and stopping."""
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


def replay(w,lessons,pool,test,record=None):
    active=lessons.copy()
    chosen=[]
    highs=[]
    losses=[]
    history=[]
    for n in range(5):
        left=[i for i in range(16) if i not in chosen]
        q=[x for x,y in test]+[pool[i][0] for i in left]
        p,cond,labels=distribution(active,w,q)
        acts=[next((y for prob,y in zip(r,labels) if prob>=.75-1e-12),-1) for r in p[:24]]
        if record is not None:
            z=record['history'][n]
            assert z['actions']==acts and np.max(abs(p[:24]-np.array(z['p'])*1e-7))<5.001e-8
        history.append(acts)
        losses.append(sum(0 if a==y else 1 if a==-1 else 4 for a,(x,y) in zip(acts,test)))
        if n==4:
            break
        values=[-sum(v*math.log(v) for v in r if v>0)-c for r,c in zip(p[24:],cond[24:])]
        idx=next(i for i,v in zip(left,values) if max(values)-v<=1e-10)
        highs.append(max(0,round(max(values)*1e8)))
        chosen.append(idx)
        active.append(pool[idx])
    return dict(order=chosen,highs=highs,costs=losses),history


def stop(values,cut):
    n=0
    while n<4 and values[n]>cut:
        n+=1
    return n


def audit(root):
    fit=read(root/'fit.json')
    assert fit['test']==dict(seed=761331,count=64,n=16,q=40)
    rows=read(root/'decisions.json.gz')
    assert len(rows)==384
    groups={}
    checks={}
    for seed in ('282000','283000'):
        raw=read(root/(seed+'.json.gz'))
        models,trace=fit_model(int(seed))
        assert raw['trace']==trace and len(raw['records'])==192
        w=models['learned']
        tuning={}
        for key,lessons,pool,test,_,_ in dataset(861331,32):
            tuning[key]=replay(w,lessons,pool,test)[0]
        choices=[]
        for percent in (0,2,5,10,20,30,50,70,100,400):
            threshold=percent*10**6
            counts=[stop(t['highs'],threshold) for t in tuning.values()]
            total=sum(t['costs'][j] for t,j in zip(tuning.values(),counts))
            choices.append([total+sum(counts),sum(counts),threshold])
        cut=sorted(choices[::-1],key=lambda x:x[:2])[0][-1]
        assert fit['frozen'][seed]==dict(data=tuning,choices=choices,threshold=cut)
        for key,lessons,pool,test,_,flags in dataset(761331,64):
            rec=raw['records'][key]
            values,history=replay(w,lessons,pool,test,rec)
            assert values['order']==rec['order'] and values['highs']==rec['highs']
            n=stop(values['highs'],cut)
            assert n==rec['n']
            active=lessons+[pool[i] for i in values['order'][:n]]
            state=rec['state']
            assert fingerprint(state['body'])==state['checksum']
            assert state['body']==dict(d=len(test[0][0]),version=16+n,slots=[[list(x),y] for x,y in active])
            best=min((loss+i,i) for i,loss in enumerate(values['costs']))[1]
            gold=[y for x,y in test]
            assert rows[seed+'/'+key]==dict(gold=gold,flag=flags[16:],actions=history,n=n,best=best)
            before={j for j,y in enumerate(gold) if history[0][j]==y}
            special={j for j,x in enumerate(flags[16:]) if x}
            group=groups.setdefault(seed+'/'+key.split('/')[0],{})
            for m,i in zip(('0','1','2','3','4','adaptive','oracle'),(0,1,2,3,4,n,best)):
                ans=history[i]
                right={j for j,y in enumerate(gold) if ans[j]==y}
                wrong={j for j,y in enumerate(gold) if ans[j]>=0 and ans[j]!=y}
                loss=values['costs'][i]
                metrics=dict(n=24,correct=len(right),wrong=len(wrong),defer=ans.count(-1),
                    cost=loss,total=loss+i,asks=i,flag=len(special),flag_error=len(wrong&special),
                    repair=len(right-before),damage=len(before-right))
                z=group.setdefault(m,{'hist':[0,0,0,0,0]})
                z['hist'][i]+=1
                for k,num in metrics.items():
                    z[k]=z.get(k,0)+num
        these=[(k,g) for k,g in groups.items() if k.startswith(seed+'/')]
        for k,g in these:
            checks[k+'/error']=g['adaptive']['wrong']/1536<=.05
            checks[k+'/total']=g['2']['total']>=g['adaptive']['total']
            checks[k+'/damage']=g['2']['damage']>=g['adaptive']['damage']
        totals={m:sum(g[m]['total'] for _,g in these) for m in ('0','1','2','3','4','adaptive')}
        checks[seed+'/fixed']=all(totals['adaptive']<totals[str(j)] for j in range(5))
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified threshold, question order, probabilities, stopping and all comparisons.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
