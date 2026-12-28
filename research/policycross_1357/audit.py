"""Reproduce the matched histories and recompute independent centered deviations."""
from pathlib import Path
from itertools import islice
from collections import Counter
import sys
import numpy as np
from train import ROOT,read
from questionvalue_1356.audit import design,allowed,vector,world,combine,forward
METHODS=['A','B','blindA','blindB','random','rare','exclude','balance']


def audit(root):
    train=[i for i in range(64) if len(set([i%4,i//4%4,i//16]))<3]
    seeds=list(range(3761570,3761578))
    assert read(root/'fit.json')==dict(seeds=seeds,count=24,train=train)
    rows=read(root/'decisions.json.gz')
    doc=read(root/'score.json')
    nets={}
    packs=[]
    for model,tag in [('A','282000'),('B','283000')]:
        fitted=read(ROOT.parent/'questionvalue_1356/results'/(tag+'.json.gz'))['nets']
        nets[model]=fitted['learn']
        nets['blind'+model]=fitted['blind']
        packs.append(read(root/(tag+'.json.gz'))['records'])
    checks={}
    groups={}
    effects={}
    for size in [3,5]:
        rules,bank,paths,masks,trace=world(size)
        full=(1<<len(rules))-1
        accept={k:combine(v) for k,v in paths.items()}
        def testsets(tests):
            return [sum(1<<i for i,w in enumerate(rules) if trace(w,q)[-1]) for q in tests]
        def decidable(condition,v):
            return not (condition&v) or condition&v==condition
        def truths(condition,ones):
            return [1 if condition&v==condition else None if condition&v else 0 for v in ones]
        def labels(person,ids):
            return [(i,int(bool(accept[i,1]&(1<<person)))) for i in ids]
        def restrict(hist):
            result=full
            for q,y in hist:
                result&=accept[q,y]
            return result
        for bidx,u in enumerate(seeds):
            k=str(size)+'/'+str(u)
            raw=packs[bidx//4][k]
            blocks=rows[k]
            assert len(blocks)==len(raw)==24
            stats={m:Counter() for m in METHODS}
            disagree=[0]*(3 if size==3 else 6)
            uneven=opposite=0
            for (p,ids,panels,tests),rec,block in zip(islice(design(u,False,size,train),24),raw,blocks,strict=True):
                ones=testsets(tests)
                assert set(rec)==set(METHODS) and set(block)==set(METHODS)|{'different'}
                empty={}
                for m in METHODS:
                    h=labels(p,ids)
                    rem=restrict(h)
                    known=[sum(decidable(rem,v) for v in ones)]
                    counts=[rem.bit_count()]
                    record=rec[m]
                    for panel,r in zip(panels,record['report'],strict=True):
                        opts=allowed(h,bank,paths,masks)
                        feats,rare,unc=zip(*(vector(i,h,opts,bank) for i in panel))
                        scores=[]
                        if m in nets:
                            scores=np.rint(forward(nets[m],feats,m.startswith('blind'))*1e7).astype(int).tolist()
                            j=scores.index(max(scores))
                        elif m=='balance':
                            scores=[min((rem&accept[i,z]).bit_count() for z in (0,1)) for i in panel]
                            j=scores.index(max(scores))
                        elif m=='random':
                            j=0
                        else:
                            j=min(range(8),key=lambda i:(int(m=='exclude' and not unc[i]),rare[i],i))
                        assert r==dict(chosen=j,scores=scores)
                        h+=labels(p,[panel[j]])
                        rem&=accept[h[-1]]
                        counts.append(rem.bit_count())
                        known.append(sum(decidable(rem,v) for v in ones))
                    local=full
                    for i,options in enumerate(allowed(h,bank,paths,masks)):
                        local&=combine(masks[i][b] for b in options)
                    assert local&rem==rem and rem&(1<<p)
                    assert record['ids']==[q for q,_ in h] and record['ys']==[v for _,v in h]
                    check=dict(counts=counts,known=known)
                    for name,condition in [('full',rem),('local',local)]:
                        values=truths(condition,ones)
                        assert values==record[name]
                        right=32-values.count(None)
                        check[name]=dict(correct=right,wrong=0,unsafe=0,miss=known[-1]-right)
                    assert block[m]==check
                    empty[m]=sum(counts[j]==counts[j-1] for j in range(1,len(counts)))
                    stats[m].update(right=known[-1],local=check['local']['correct'],empty=empty[m],remaining=counts[-1])
                changed=[x['chosen']!=y['chosen'] for x,y in zip(rec['A']['report'],rec['B']['report'])]
                assert changed==block['different']
                disagree=[x+int(y) for x,y in zip(disagree,changed)]
                if empty['A']!=empty['B']:
                    uneven+=1
                    few,many=sorted(['A','B'],key=empty.get)
                    opposite+=int(block[few]['known'][-1]<block[many]['known'][-1])
            groups[k]=dict(methods=stats,disagree=disagree,uneven=uneven,opposite=opposite)
            checks[k+'/safety']=True
        series={m:[groups[str(size)+'/'+str(u)]['methods'][m]['right'] for u in seeds] for m in METHODS}
        sums={m:sum(v) for m,v in series.items()}
        wins={}
        for m in ('A','B'):
            wins[m]=sum(x>y for x,y in zip(series[m],series['random']))
            key=str(size)+'/'+m+'/'
            for n in ('random','rare','exclude','blind'+m):
                checks[key+n]=sums[m]-sums[n]>0
            checks[key+'balance']=sums[m]*10>=sums['balance']*9
            checks[key+'wins']=wins[m]>6
        center=(sums['A']+sums['B'])/16
        total=model=env=interaction=0.
        for m in ['A','B']:
            mu=sums[m]/8
            for j,x in enumerate(series[m]):
                batch=(series['A'][j]+series['B'][j])/2
                total+=(x-center)**2
                env+=(batch-center)**2
                model+=(mu-center)**2
                interaction+=(x-mu-batch+center)**2
        effects[str(size)]=dict(totals=sums,wins=wins,total=int(16*total),model=int(16*model),
            environment=int(16*env),interaction=int(16*interaction))
    assert set(rows)==set(groups)
    assert doc==dict(groups=groups,effects=effects,checks=checks,keep=all(checks.values()))
    print('Verified common inputs, paired returns, abstentions and decomposition.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
