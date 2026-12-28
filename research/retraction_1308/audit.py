"""Reconstruct every intervention from exact archive responses and measured fast state."""
from pathlib import Path
import sys
from itertools import combinations
from train import ROOT,read,prior


def tables(t):
    src=dict(zip(t['codes'],t['values']))
    pairs=t['questions']
    triples=[sum(1<<i for i in x) for x in combinations(range(14),3)]
    order=[None]+list(combinations(range(14),2))
    idx=order.index(tuple(sorted(t['change'][:2])))
    assert len(order)==92 and len(pairs)==91
    bits=[]
    test=[]
    for pair in order:
        def project(x):
            if pair:
                u,v=pair
                if bool(x&2**u)!=bool(x&2**v):
                    x^=2**u+2**v
            return sum(2**j for j in range(14) if x&2**t['visible'].index(j))
        bits.append([src[project(x)] for x in pairs])
        test.append([src.get(project(x),-3) for x in triples])
    masks=[sum(2**i for i,v in enumerate(col) if v) for col in zip(*bits)]
    bank=masks+[x^y for x,y in combinations(masks,2)]
    return bank,test,idx


def verify(task,j,steps,old):
    masks,test,idx=task
    def best(live):
        score=0
        addr=None
        for ix,z in enumerate(masks):
            gain=(live&z).bit_count()*(live&~z).bit_count()
            if gain>score:
                score,addr=gain,ix
        return addr
    def keep(live,addr,value):
        return live&(masks[addr] if value else ~masks[addr])
    def decisions(live):
        take=[i for i in range(92) if live&(1<<i)]
        result=[]
        for k in range(364):
            a={test[i][k] for i in take}
            result.append(min(a) if a in ({0},{1}) else -4)
        return dict(live=take,now=result)
    all_live=(1<<92)-1
    live=all_live
    sim=[]
    asked=[None]*12
    log=[]
    views={}
    extra=0
    same=True
    for i,s in enumerate(steps):
        value=k=None
        if i<12:
            k=i
            value=2
            sim.append(value)
        elif i<20 or j%2==0:
            if i==20:
                k=0
                addr=asked[k]
            else:
                addr=best(live)
                if addr is not None:
                    k=i-12 if i<20 else i-13
                    asked[k]=addr
                    extra+=int(i>20)
            if k is not None:
                value=int(bool(masks[addr]&(1<<idx)))^int(i==12 and j%2==0)
                sim[k]=value
        assert s['asked'][j]==asked and (s['destinations'][j],s['values'][j])==(k,value)
        if i:
            assert s['before'][j]==steps[i-1]['after'][j]
        stats=s['stats'][j]
        if k is None:
            assert stats is None and s['after'][j]==s['before'][j]
        else:
            assert set(stats)=={'m2.','m4.'}
            for v in stats.values():
                assert v['rank']==len(sim) and v['current']<=1e-6 and v['spill']<=1e-6
        r=s['reads'][j]
        vals=[max(range(4),key=lambda l:a[l]+b[l]) for a,b in r['score'][:len(sim)]]
        assert vals==sim==r['reverse'][:len(sim)] and max(r['scoreGap'],r['coverGap'])<=1e-6
        assert all((a+b)/2>.99 for a,b in r['coverage'][:len(sim)])
        live=all_live
        for q,y in zip(asked,vals):
            if q is not None:
                live=keep(live,q,y)
        if 12<=i<20 and k is not None:
            log.append([addr,value,live.bit_count()])
        if i>=19:
            snap=decisions(live)
            assert s['snapshot'][j]==snap
            if i==19:
                views['before']=snap['now']
                assert old['log']==log and old['now']==snap['now'] and old['live']==snap['live']
            else:
                same=same and snap==steps[19]['snapshot'][j] and s['after'][j]==steps[19]['after'][j]
            if i==20:
                views['corrected']=snap['now']
                views['first']=decisions(keep(all_live,asked[0],vals[0]))['now']
                rewrite=all_live
                trace=[]
                actual=[q for q in asked if q is not None]
                for v in vals[:len(actual)]:
                    q=best(rewrite)
                    if q is None:
                        break
                    trace.append(q)
                    rewrite=keep(rewrite,q,v)
                changed=trace!=actual
                views['rewrite']=decisions(rewrite)['now']
            if i==24:
                views['after']=snap['now']
    return dict(gold=test[idx],views=views,match=True,issues=0,same=same,newPath=changed,asked=len(log),extra=extra)


def audit(root):
    fit=read(root/'fit.json')
    assert fit==prior('fit.json')['14'][:4]
    rows=read(root/'decisions.json.gz')
    doc=read(root/'score.json')
    tasks=[tables(t) for t in fit]
    slots=[[18,26,34],[18,26,35],[19,26,34],[17,26,34],[16,26,34],[18,24,35],[18,27,35],[18,25,35],
           [19,24,34],[19,24,35],[16,24,34],[18,24,34]]
    groups={}
    checks={}
    for seed in ('282000','283000'):
        data=read(root/(seed+'.json.gz'))
        hist=prior(seed+'.json.gz')['rows']['14']
        assert data['items']==(slots if seed=='282000' else slots[::-1])
        assert data['weights'] and len(data['steps'])==25 and data['seed']==int(seed)
        first=gain=wrong=after=valid=0
        for j in range(8):
            key=seed+'/'+str(j)
            old=hist[j//2]['events']['joint']['swap' if j%2 else 'flip']
            r=verify(tasks[j//2],j,data['steps'],old)
            assert rows[key]==r
            y=r.pop('gold')
            views=r.pop('views')
            variants={}
            for m,p in views.items():
                skip=sum(v==-4 for v in p)
                hits=sum(a==b for a,b in zip(p,y,strict=True))
                variants[m]=dict(correct=hits,skip=skip,wrong=len(y)-hits-skip)
            n=sum(v in {0,1} for v in y)
            groups[key]=dict(valid=n,variants=variants,**r)
            checks[key+'/state']=True
            if j%2:
                checks[key+'/fixed']=r['same'] and r['extra']==0
            else:
                a,b,c=[variants[k] for k in ('first','corrected','after')]
                checks[key+'/gain']=a['correct']<=b['correct']<=c['correct'] and b['wrong']==c['wrong']==0
                first+=a['correct']
                gain+=b['correct']
                wrong+=variants['before']['wrong']-b['wrong']
                after+=c['correct']
                valid+=n
        checks[seed+'/effect']=gain>first and wrong>0
        checks[seed+'/cover']=100*after>=95*valid
    assert set(rows)==set(groups) and doc==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Replayed the actual and hypothetical questions, stored values and corrections.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
