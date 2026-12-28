"""Independent partition audit with bit sets of all deterministic explanations."""
from pathlib import Path
from itertools import product
from collections import Counter
import sys
import numpy as np
from train import ROOT,read


def world(size):
    rules=[list(map(int,format(i,'0'+str(2*size)+'b')[::-1])) for i in range(4**size)]
    bank=[(a,seq) for length in (2,3) for a in (0,1) for seq in product(range(size),repeat=length)]
    def trace(rule,q):
        a,seq=q
        state=[]
        for op in seq:
            a=rule[op*2+a]
            state.append(a)
        return tuple(state)
    paths={}
    for j,q in enumerate(bank):
        by_answer=[{},{}]
        for i,w in enumerate(rules):
            seq=trace(w,q)
            grp=by_answer[seq[-1]]
            grp[seq]=grp.get(seq,0)|(1<<i)
        for v in range(2):
            paths[j,v]=list(by_answer[v].values())
    masks=[[sum(1<<i for i,r in enumerate(rules) if r[j]==v) for v in (0,1)] for j in range(2*size)]
    return rules,bank,paths,masks,trace


def combine(s):
    mask=0
    for x in s:
        mask|=x
    return mask


def prune(rows):
    remaining=[s[:] for s in rows]
    while all(remaining):
        valid=[combine(s) for s in remaining]
        nxt=[[m for m in s if all(m&v for v in valid)] for s in remaining]
        if nxt==remaining:
            return remaining
        remaining=nxt
    return []


def audit(root):
    cfg=read(root/'fit.json')
    assert cfg==dict(count=64,seeds=[3761550,4761550],sizes=[3,5])
    rows=read(root/'decisions.json.gz')
    doc=read(root/'score.json')
    assert len(rows)==384
    groups={}
    checks={}
    gains=Counter()
    for size in [3,5]:
        rules,bank,paths,masks,trace=world(size)
        full=(1<<len(rules))-1
        def domains(rows):
            constraints=[combine(group) for group in rows]
            return [[b for b in (0,1) if all(c&mask[b] for c in constraints)] for mask in masks]
        def cover(table):
            bits=full
            for pair,options in zip(masks,table):
                bits&=combine(pair[v] for v in options)
            return bits
        for seed,u in zip(['282000','283000'],cfg['seeds']):
            data=read(root/(seed+'.json.gz'))
            assert len(data)==192
            model=read(ROOT.parent/'inversion_1353/results'/(seed+'.json.gz'))['learned']['full']
            w,b,h,c=map(np.array,model)
            rng=np.random.default_rng(u+size)
            subjects=list(range(64)) if size==3 else rng.choice(1024,64,replace=False).tolist()
            if size==3:
                order=rng.permutation(72).tolist()
            for p in subjects:
                tests=[]
                for n in range(4,12):
                    a=int(rng.integers(2))
                    while True:
                        seq=rng.integers(size,size=n).tolist()
                        if seq!=seq[::-1]:
                            break
                    tests.extend([(a,seq),(a,seq[::-1])])
                truth=[trace(rules[p],q)[-1] for q in tests]
                ones=[sum(1<<i for i,t in enumerate(rules) if trace(t,q)[-1]) for q in tests]
                def classify(mask):
                    assert mask
                    return [0 if not v&mask else 1 if v&mask==mask else None for v in ones]
                fixed=rng.choice(len(bank),4 if size==3 else 7,replace=False).tolist()
                orders={'random'+str(size):fixed}
                if size==3:
                    state=full
                    ids=[]
                    for _ in range(4):
                        def balance(i):
                            return min((state&combine(paths[i,v])).bit_count() for v in [0,1])
                        picked=max((i for i in order if i not in ids),key=balance)
                        ids.append(picked)
                        state&=combine(paths[picked,trace(rules[p],bank[picked])[-1]])
                    orders['active']=ids
                for mode,ix in orders.items():
                    key=seed+'/'+mode
                    r=data[mode+'/'+str(p)]
                    labels=[trace(rules[p],bank[i])[-1] for i in ix]
                    assert r['ids']==ix and r['answers']==labels
                    assert tests==[(q['start'],q['ops']) for q in r['tests']]
                    lessons=[paths[i,v] for i,v in zip(ix,labels)]
                    keep=full
                    for s in lessons:
                        keep&=combine(s)
                    assert keep&(1<<p)
                    known=[v is not None for v in classify(keep)]
                    valid=prune(lessons)
                    subs=[full]
                    peak=1
                    for group in valid:
                        subs=[a&z for a in subs for z in group if a&z]
                        peak=max(peak,len(subs))
                    assert combine(subs)==keep and r['merged']==len(subs) and r['peak']==peak
                    base=domains(valid)
                    positions=[i for i,v in enumerate(base) if len(v)==2] or [None]
                    arms={'first':positions[0]}
                    if size==3:
                        hidden=b.copy()
                        for i,v in zip(ix,labels):
                            hidden+=w[i]+(2*v-1)*w[72+i]
                        scores=np.tanh(hidden)@h+c
                        assert np.allclose(scores,r['scores'],rtol=0,atol=1e-10)
                        arms['guided']=None if positions==[None] else min(positions,key=lambda j:abs(scores[j]))
                    else:
                        assert r['scores'] is None
                    assert r['arms']==arms and r['positions']==positions
                    ans={'joined':classify(keep)}
                    trials=[]
                    for pos in positions:
                        tables=[base] if pos is None else [domains(z) for bit in masks[pos]
                                                            if (z:=prune(lessons+[[bit]]))]
                        merged=combine(cover(t) for t in tables)
                        assert merged&keep==keep
                        bound=classify(merged)
                        trials.append(bound)
                        for m,j in arms.items():
                            if j!=pos:
                                continue
                            ans[m+'Bound']=bound
                            raw=[]
                            for a,seq in tests:
                                ends=set()
                                for table in tables:
                                    out=[a]
                                    for op in seq:
                                        out=list(set().union(*(table[2*op+x] for x in out)))
                                    ends.update(out)
                                raw.append(ends.pop() if len(ends)==1 else None)
                            ans[m]=raw
                    ans['all']=[next((x for x in col if x is not None),None) for col in zip(*trials)]
                    assert trials==r['trials'] and ans==r['result']
                    methods={}
                    for m,pred in ans.items():
                        correct=sum(x==y for x,y in zip(pred,truth))
                        assert correct==16-pred.count(None)
                        assert all(x is None or ok for x,ok in zip(pred,known))
                        methods[m]=dict(right=correct,wrong=0,unsafe=0,miss=sum(known)-correct)
                    for m in arms:
                        for left,right in ((m,m+'Bound'),(m+'Bound','all'),('all','joined')):
                            assert all(x is None or x==y for x,y in zip(ans[left],ans[right]))
                    count=len(positions) if None not in positions else 0
                    assert rows[key+'/'+str(p)]==dict(known=known,truth=truth,candidates=keep.bit_count(),
                        methods=methods,peak=peak,merged=len(subs),splits=count,regress=0)
                    g=groups.setdefault(key,dict(known=0,methods={m:Counter() for m in ans},
                            peak=0,regress=0,splits=0,merged=0,candidates=0))
                    for m,stats in methods.items():
                        g['methods'][m].update(stats)
                    g['known']+=sum(known)
                    g['peak']=max(peak,g['peak'])
                    g['splits']+=count
                    g['merged']+=len(subs)
                    g['candidates']+=keep.bit_count()
                    gains[size]+=methods['all']['right']-methods['firstBound']['right']
    for key,g in groups.items():
        checks[key+'/sound']=True
        checks[key+'/exact']=g['methods']['joined']['right']==g['known']
        checks[key+'/coverage']=g['methods']['all']['right']>=.95*g['known']
    for size in [3,5]:
        checks[str(size)+'/gain']=gains[size]>0
    assert doc==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified cross-lesson joins, individual trials and free versus consistent reads.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
