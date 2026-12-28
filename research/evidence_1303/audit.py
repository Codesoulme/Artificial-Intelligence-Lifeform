"""Independent projected labels, checks for each pair of scores, all-permutation control."""
from pathlib import Path
import sys
from itertools import combinations,permutations
import numpy as np
from train import ROOT,read,learn


def verify(x,links,items,actual,params):
    left=np.array([bool(x&(1<<i)) for i in range(len(links))])
    right=np.array([[bool(s&(1<<j)) for j in links] for s,_ in items])
    xy=np.stack([np.sum((left==u)&(right==v),1) for u,v in [(0,0),(0,1),(1,0),(1,1)]],axis=1)
    votes=np.array([v for _,v in items])
    pred={}
    for name,coeff in params.items():
        scores=xy@coeff[:4]+coeff[4]
        probs=1/(1+np.exp(-scores))
        peaks=[float(np.max(probs[votes==i],initial=0)) for i in range(2)]
        assert np.allclose(actual[name],peaks,atol=1e-11,rtol=0)
        pred[name]=[0 if z<=.1 else 1 if z>=.9 else None for z in peaks]
    return pred


def action(code):
    return {(0,1):1,(1,0):0}.get(tuple(code))


def bags(c,s,m):
    lookup=dict(zip(c['codes'],c['mem']))
    y=lookup[s]
    near=sorted(set(lookup)-{s},key=lambda a:(bin(a^s).count('1'),a))[:3]
    if m==1:
        return [(x,lookup[x]) for x in near+[s]]
    if m==2:
        del lookup[s]
    if m==3:
        return [(x,1-y) for x in near]
    if m==4:
        lookup[near[0]]=1-y
        return list(lookup.items())+[(near[0],1-y)]*31
    extra={5:[(s,y)]*7,6:[(s,1-y)],7:[(s,1-y)]*7}
    return list(lookup.items())+extra.get(m,[])


def audit(root):
    fit=read(root/'fit.json')
    tests=read(root/'decisions.json.gz')
    doc=read(root/'score.json')
    assert len(tests)==2912
    groups={}
    checks={}
    for seed in ('282000','283000'):
        data=read(root/(seed+'.json.gz'))
        params,trace=learn(int(seed))
        assert trace==data['trace'] and len(data['snap'])==1024 and len(data['noise'])==432
        for k in range(1,5):
            for m in range(8):
                group=f'{seed}/s/{k}/{m}'
                z={name:dict(states=0,actions=0,unsafe=0,repeat=0) for name in params}
                for n,t in enumerate(fit['snap']):
                    c=t['kinds'][k-1]
                    for q,s in enumerate(c['query']):
                        name=f'{n}/{k}/{q}'
                        raw=data['snap'][name]
                        items=bags(c,s,m)
                        x=sum(2**t['links'].index(i) for i in range(8) if s&(1<<i))
                        pred=verify(x,t['links'],items,raw[m],params)
                        want=[int((s,i) in items) for i in range(2)]
                        same={tag:raw[m][tag]==raw[0][tag] for tag in params}
                        assert tests[seed+'/s/'+name][m]==dict(want=want,pred=pred,same=same)
                        for tag,bits in pred.items():
                            a=z[tag]
                            a['states']+=int(bits==want)
                            a['actions']+=int(action(bits)==action(want))
                            a['unsafe']+=int(action(bits) is not None and sum(want)!=1)
                            a['repeat']+=int(same[tag])
                groups[group]=z
                a=z['free']
                checks[group]=a['states']/256>=.95 and a['actions']==256 and (m!=5 or a['repeat']==256)
        for w in (4,6,8):
            universe=np.array(list(permutations(range(w))))
            codes=[(1<<a)|(1<<b) for a,b in combinations(range(w),2)]
            for f in range(3):
                key=f'{seed}/n/{w}/{f}'
                agg={t:[] for t in ['enum','fixed','free','fixedR','freeR']}
                for j,t in enumerate(fit['noise'][str(w)]):
                    rows=list(zip(codes,t['mem']))
                    p=t['maps'][f]
                    good=universe[(universe==np.array(p)).sum(1)>=w-1].tolist()
                    good.sort(key=lambda a:next((i for i,v in enumerate(a) if v!=p[i]),-1))
                    for i,x in enumerate(t['order'][0]):
                        r=data['noise'][f'{w}/{f}/{j}'][i]
                        def value(perm):
                            mapped=sum(1<<v for u,v in enumerate(perm) if x&(1<<u))
                            return dict(rows).get(mapped)
                        want=value(t['p'])
                        possible={value(a) for a in good}
                        control=next(iter(possible)) if len(possible)==1 else None
                        acts={'enum':control}
                        assert len(good)==len(r['repaired'])
                        raw=verify(x,p,rows,r['direct'],params)
                        fixes=[verify(x,a,rows,z,params) for a,z in zip(good,r['repaired'])]
                        for tag in params:
                            acts[tag]=action(raw[tag])
                            values={action(fix[tag]) for fix in fixes}
                            acts[tag+'R']=next(iter(values)) if len(values)==1 else None
                        assert tests[key+'/'+str(j)][i]==dict(want=want,actions=acts)
                        for m,v in acts.items():
                            agg[m].append((v,want,control))
                z={}
                for m,seq in agg.items():
                    hit=sum(v==y and v is not None for v,y,c in seq)
                    skip=sum(v is None for v,y,c in seq)
                    z[m]=dict(correct=hit,wrong=len(seq)-hit-skip,skip=skip,
                              unsafe=sum(c is None and v is not None for v,y,c in seq),
                              covered=sum(c is not None and v==y for v,y,c in seq))
                groups[key]=z
                if f<2:
                    a=z['free']
                    checks[key]=a['wrong']+a['unsafe']==0 and 20*a['covered']>=19*z['enum']['correct']
    assert doc==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified both evidence scores and agreement after enumerating compatible permutations.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
