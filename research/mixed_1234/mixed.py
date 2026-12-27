"""Frozen T1232 measurements on new T1234 matched two-task histories."""
from pathlib import Path
import sys,json,random
from itertools import permutations
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'residual_1232'))
from residual import Reader,run_batch,cli,prior,guard,pairs as old_pairs


def pairs():
    a=list(permutations(range(4),3));b=a.copy();rng=random.Random(123400)
    previous=dict(old_pairs())
    for _ in range(10000):
        rng.shuffle(b)
        if all(y not in (x,tuple((v+1)%4 for v in x),previous[x]) for x,y in zip(a,b)):
            return list(zip(a,b))
    raise AssertionError('no matching permutation')


def run(dest,base,gate,seed,arm,trained,cue,part):
    guard();assert arm=='cue'
    if (HERE/'STOP').exists():raise SystemExit('STOP')
    m=Reader(base,gate,seed,arm,trained);m.check_span=part==-1
    anchors=json.loads((HERE.parent/'ambiguity_1224/results/anchors.json').read_bytes())
    targets=[[18,25,c] for c in (34,35)]
    refs=[{r['y']:r for r in anchors if r['seed']==seed and r['query']==q} for q in targets]
    items=[[v,25,34] for v in (16,19,17)]+[[18,v,35] for v in (27,26,24)]
    assert all(len(d)==4 and all(r['source']==items[i*3] for r in d.values()) for i,d in enumerate(refs))
    tests=[*targets,*items,*prior.OLD]
    start=max(0,part);cases=pairs()[start:start+8]
    batches=[];times=[]
    for mode in (('disabled','UU') if part==-1 else ('UU','UD','DU')):
        guard()
        if (HERE/'STOP').exists():raise SystemExit('STOP')
        order=[3*((i+cue)%2)+i//2 for i in range(6)]
        def train(x,c):return (x[0],x[1],x[0]) if c=='D' else x
        labels=[train(a,mode[0])+train(b,mode[1]) for a,b in cases]
        batch,timing=run_batch(m,refs,items,tests,order,labels,mode!='disabled',part==-1)
        for i,row in enumerate(batch['rows']):
            row['scores32']={k:v[i].tolist() for k,v in m.last.items()}
            if mode in ('UD','DU'):
                assert row['steps'][:4]==batches[0]['rows'][i]['steps'][:4]
        if mode=='disabled':assert all(not v.any() for v in m.last.values())
        m.last=None
        batches.append(dict(**batch,mode=mode,order=order));times.append(timing)
    m.check();guard();dest.mkdir()
    doc=dict(keygap=m.keygap,extra=m.extra,gap32=m.gap32,seed=seed,cue=cue,part=part,tests=tests,items=items,
             identity=m.meta,spec=m.spec,projection=m.projection,batches=batches,pinvGap=m.max_diff,
             inputs=m.fit['inputs'])
    prior.dump(dest/'trace.json.gz',doc)
    prior.dump(dest/'time.json',dict(setup32=m.setup32,ns32=m.ns32,batches=times,fit=m.fit_ns,projection=m.ns,span=m.span_ns))
    print('completed',seed,cue,part,flush=True)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    p=cli();p.add_argument('cue',type=int,choices=(34,35));p.add_argument('part',type=int,choices=(-1,0,8,16))
    run(**vars(p.parse_args()))
