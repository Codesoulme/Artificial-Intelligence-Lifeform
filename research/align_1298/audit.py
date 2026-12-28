"""Independent calculation from Hamming weights and the two equal-weight addresses."""
from pathlib import Path
from itertools import permutations
from collections import Counter
import random
import sys
from train import ROOT,read,load


def audit(root):
    fit=read(root/'fit.json')
    reports=read(root/'score.json')
    rows=read(root/'decisions.json.gz')
    original=load('fit.json')
    assert fit['source']==[1,3,5,15] and len(fit['cases'])==24
    groups={}
    checks={}
    names=['none','active','bad','ideal','swap','naive']+['one'+str(n) for n in range(4)]
    for seed in ('282000','283000'):
        rng=random.Random(1298)
        results=read(root/(seed+'.json.gz'))
        assert len(results)==24
        steps=load(seed+'.json.gz')['groups'][0]['steps']
        for n,p in enumerate(permutations(range(4))):
            order=list(range(12))
            rng.shuffle(order)
            def code(x):
                return int(''.join(format(x,'04b')[i] for i in p),2)
            source=[1,3,5,15]
            q=[code([5,15,1,3][i%4]) for i in order]
            vocab=sorted(set(q))
            assert fit['cases'][n]==dict(target=vocab,order=order,query=q)
            actual={code(x):x for x in source}
            other={code(x):{3:5,5:3}.get(x,x) for x in source}
            keys=sorted(x for x in vocab if x.bit_count()==2)
            result=results[n]
            assert len(result['maps'])==2
            assert sorted(result['maps'])==sorted([[m[x] for x in vocab] for m in (actual,other)])
            assert (result['anchor'],result['answer'])==(keys[0],actual[keys[0]])
            for stage,t in enumerate((20,34)):
                key=seed+'/'+str(stage)
                summary=groups.setdefault(key,{m:dict(correct=0,wrong=0,skip=0,unknown=0) for m in names})
                tests=[]
                assert len(result['blocks'][stage])==8
                for j,r in enumerate(result['blocks'][stage]):
                    mem=[]
                    for scores in steps[t]['reads'][j]['score'][:16]:
                        out=[sum(z) for z in zip(*scores)]
                        mem.append(out.index(max(out)))
                    assert mem==r['memory']
                    def value(k):
                        return mem[k] if mem[k] in (0,1) else None
                    assert set(r['actions'])==set(names) and all(len(v)==12 for v in r['actions'].values())
                    for pos,i in enumerate(order):
                        x=q[pos]
                        a,b=actual[x],other[x]
                        raw=original[1]['objects'][5+i]
                        u,v=int(raw[4]>raw[0]),int(max(raw[1:4])>max(raw[0],raw[4]))
                        assert a==[1,3,5,15][2*u+v]
                        y=[u*v,u,v,1,max(u,v),int(u==v),int(u<=v),int(u>=v)][j]
                        if stage and not(u or v):
                            y=1-y
                        ideal=value(a)
                        assert ideal==(None if stage==0 and a==5 else y)
                        base=ideal if ideal==value(b) else None
                        pred=dict(ideal=ideal,active=ideal,none=base,bad=value(b),naive=value(x),
                                  swap=value(4-a if a in (1,3) else a))
                        for z,anchor in enumerate(vocab):
                            pred['one'+str(z)]=ideal if anchor in keys else base
                        assert pred=={m:r['actions'][m][pos] for m in names}
                        tests.append(dict(item=i,person=j,want=y,actions=pred))
                        for m,val in pred.items():
                            counts=summary[m]
                            counts['correct']+=int(val==y)
                            counts['skip']+=int(val is None)
                            counts['wrong']+=int(val is not None and val!=y)
                            counts['unknown']+=int(val is not None and ideal is None)
                assert tests==rows[key+'/'+str(n)]
    assert len(rows)==96
    for k,g in groups.items():
        checks[k+'/same']=g['active']==g['ideal']
        checks[k+'/safe']=not sum(g[m]['wrong']+g[m]['unknown'] for m in names if m not in ('swap','naive','bad'))
        checks[k+'/gain']=g['active']['correct']>g['none']['correct']
        assert sum(g['one'+str(i)]['correct'] for i in range(4))==2*(g['active']['correct']+g['none']['correct'])
        checks[k+'/swap']=g['swap']['wrong']!=0
    assert reports==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified weights, two compatible alignments and all frozen decisions.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
