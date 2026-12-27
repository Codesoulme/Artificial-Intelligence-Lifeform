"""Test on mixtures of readbacks from three different individuals."""
from collections import Counter,defaultdict
from itertools import product
from pathlib import Path
import sys
import time
from train import HOME, CURVE, archive, digest, flip, read, save, select, swap

CONTROLS=('cue','two','shared','single','abstain')
CHECKS=('reference','one','pair','reverse','refit')
CUE_MASK=sum(1<<j for j in range(8) if j&1)
TWO_MASK=sum(1<<j for j in range(8) if j.bit_count()>=2)


def infer(q,own,next_pool,last_pool,fit):
    key=str(q[2])
    masks=fit['curve']['24'][key]['winners']
    pool=sorted(own+next_pool+last_pool)
    assert len({x for x,v in pool})==len(pool)
    swapped=flip(pool)
    out={f'n{n}':select(q,pool,fit['curve'][str(n)][key]['winners']) for n in CURVE}
    out.update(main=out['n24'],one=select(q,own,masks),pair=select(q,own+next_pool,masks),
               reverse=select(q,pool[::-1],masks),frozen=select(swap(q),swapped,masks),
               refit=select(swap(q),swapped,fit['swapped'][key]['winners']),
               cue=select(q,pool,[CUE_MASK]),two=select(q,pool,[TWO_MASK]),
               shared=select(q,pool,fit['shared']['winners']),
               single=select(q,pool,fit['single'][key]['winners']),abstain=None)
    return out


def evaluate(fit):
    folder='fresh_1263'
    cases=archive(folder,'decisions.json.gz')
    rows={}
    for seed,first in product((282000,283000),(34,35)):
        layout=[]
        for i in range(3):
            doc=archive(folder,f'{seed}-c{first}-b{i}.json.gz')
            layout.append(doc['branches']['early']['questions'][:8])
        for j,step in product(range(8),range(1,10)):
            keys=[f'{seed}-{first}-{8*i+j:02}-{step}' for i in range(3)]
            states=[cases[key]['arms']['early'] for key in keys]
            pools=[[(tuple(x),v) for x,v in zip(q[2:],s['pred'],strict=True) if v is not None]
                   for q,s in zip(layout,states,strict=True)]
            for i,key in enumerate(keys):
                for side in range(2):
                    q=tuple(layout[i][side])
                    pred=infer(q,pools[i],pools[(i+1)%3],pools[(i+2)%3],fit)
                    pred['reference']=states[i]['targets'][side]
                    rows[key+'-'+str(side)]=dict(query=list(q),answers=pred,**cases[key]['table'][side])
    assert len(rows)==1728
    return rows


def score(rows):
    counts=defaultdict(lambda:defaultdict(Counter))
    for key,r in rows.items():
        seed,first,n,step,side=key.split('-')
        gold=r['gold']
        answers=r['answers']
        main=answers['main']
        for k,v in answers.items():
            for group in ('all',seed,'cue'+str(r['query'][2]),'first'+first,'block'+str(int(n)//8),r['kind']):
                counts[group][k].update(n=1,right=int(v==gold),different=int(v!=main),
                    fixed=int(v!=gold==main),lost=int(main!=gold==v),answered=int(v is not None),
                    miss=int(v is None and gold is not None),wrong=int(v is not None and v!=gold))
    consistent=all(counts['all'][k]['different']==0 for k in CHECKS)
    better=all(counts[g]['main']['right']>counts[g][m]['right'] for g in ('282000','283000') for m in CONTROLS)
    use=all(any(r['query'][2]==c and r['gold'] is not None and r['answers']['main'] is not None
                for r in rows.values()) for c in (34,35))
    return dict(consistent=consistent,better=better,use=use,keep=consistent and better and use,
                groups={k:{m:dict(v) for m,v in g.items()} for k,g in counts.items()})


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    fit=read(Path(sys.argv[2])/'fit.json' if len(sys.argv)>1 else HOME/'results/fit.json')
    start=time.perf_counter_ns()
    rows=evaluate(fit)
    doc=score(rows)
    duration=time.perf_counter_ns()-start
    if len(sys.argv)==1:
        base=HOME/'results'
        assert doc==read(base/'score.json') and rows==read(base/'decisions.json.gz')
        assert all(digest(base/k)==v for k,v in read(base/'records.json').items())
    else:
        root=Path(sys.argv[1])
        save(root,'score.json',doc)
        save(root,'decisions.json.gz',rows)
        save(root,'score-time.json',dict(ns=duration))
    print('Scored 1728 decisions',doc['keep'],doc['groups']['all']['main'])
