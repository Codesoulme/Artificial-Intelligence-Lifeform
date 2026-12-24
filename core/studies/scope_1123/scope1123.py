import numpy as np
from itertools import combinations,product
from math import comb
from state1121 import net

BUDGET=(1,3,5)

def plan(m,x,trial):
    base=net(x,m['after'][0],False)>.5
    full=np.stack([net(x,w,False)>.5 for w in m['learned'][:,0]])
    anchor=(x[None,:,None,:]==trial[:,None,:,:]).all(-1).any(-1)
    assert np.all(anchor.sum(1)==2)
    local=np.where(anchor,full,base);different=local!=full
    assert np.all((different.sum(1)>=5)&(different.sum(1)<=7))
    order=np.stack([np.flatnonzero(v)[:5] for v in different])
    return dict(base=base,full=full,local=local,anchor=anchor,pick=order)

def noise(n,shared):
    if shared:return np.zeros((2,n),bool)^np.array([False,True])[:,None],np.array([.85,.15])
    flip=np.array(list(product((False,True),repeat=n)),bool);k=flip.sum(1)
    return flip,.15**k*.85**(n-k)

def choose(v,shared):
    n=v.shape[-1];err,p=noise(n,shared);assert np.isclose(p.sum(),1.)
    yes=np.logical_xor(v[:,None,:],err[None,:,:]).sum(2)
    return ((yes*2>n)+.5*(yes*2==n))@p

def random_success(n,d,shared):
    value=0.
    for k in range(n+1):
        prob=comb(d,k)*comb(126-d,n-k)/comb(126,n)
        value+=prob*(float(choose(np.ones((1,k),bool),shared)[0]) if k else .5)
    return value

def score(a,exam,tick):
    full=a['full'];local=a['local'];base=a['base'];pick=a['pick'];dif=full!=local
    assert np.array_equal(base,exam['y']) and np.array_equal(full,exam['third'])
    assert np.all(np.take_along_axis(dif,pick,axis=1)) and not np.any(dif&a['anchor'])
    assert all(len(set(v))==5 for v in pick)
    sizes=dif.sum(1);result={}
    for shared in (False,True):
        for n in BUDGET:
            tick();v=np.tile(np.array([[False],[True]]),(1,n));probs=choose(v,shared)
            data=[];partial=[];cases=0
            for j,d in enumerate(sizes):
                d=int(d);random=random_success(n,d,shared)
                for truth_global,truth in enumerate((local[j],full[j])):
                    hit_local=local[j]==truth;hit_full=full[j]==truth;change=base!=truth
                    for h,p in enumerate((probs[truth_global],random if truth_global else 1.-random,0.,1.)):
                        correct=hit_full*p+hit_local*(1.-p)
                        data.append([h,p if truth_global else 1.-p,correct[change].mean(),correct[~change].mean(),correct.mean()])
                keys=np.flatnonzero(dif[j]);subsets=list(combinations(range(d),d//2));cases+=len(subsets)
                subset=np.zeros((len(subsets),d),bool);subset[np.arange(len(subsets))[:,None],np.array(subsets)]=True
                q=np.isin(keys,pick[j,:n]);assert q.sum()==n
                prob=choose(subset[:,q],shared);acc=np.where(subset,prob[:,None],1.-prob[:,None])
                upper=np.maximum(subset.mean(1),1.-subset.mean(1));unread=acc[:,~q]
                partial.append([acc.mean(),unread.mean(),1.-d*(1.-acc.mean())/128,upper.mean(),np.mean(prob)])
            allrows=np.array(data);stats={}
            for h,name in enumerate(('active','random','local','full')):
                rows=allrows[allrows[:,0]==h,1:];stats[name]=dict(zip(('scope','change','stable','all'),rows.mean(0).tolist()))
            stats['partial']=dict(zip(('disagree','unread','all','ceiling','global_rate'),np.mean(partial,axis=0).tolist()),cases=cases)
            result[('shared' if shared else 'independent')+str(n)]=stats
    top=result['independent5'];s=top['active'];good=min(s[k] for k in ('scope','change','stable'))>=.95 and s['scope']>top['random']['scope']
    general=good and result['shared5']['active']['scope']>=.95 and min(result[k]['partial']['unread'] for k in ('independent5','shared5'))>=.9
    return dict(passed=bool(good),transfer=bool(general),sizes=sizes.tolist(),results=result)
