"""Use the T1230 reader and episode unchanged. Vary only the synthetic curriculum."""
import sys,json,random
from itertools import permutations
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'span_1230'))
from span import Reader,run_batch,cli,prior,guard


def pairs():
    a=list(permutations(range(4),3));b=a.copy();rng=random.Random(123100)
    for _ in range(1000):
        rng.shuffle(b)
        if all(y!=x and y!=tuple((v+1)%4 for v in x) for x,y in zip(a,b)):return list(zip(a,b))
    raise AssertionError('no matching permutation')


def run(dest,base,gate,seed,arm,trained,cue,part):
    guard();assert arm=='cue'
    if (HERE/'STOP').exists():raise SystemExit('STOP')
    m=Reader(base,gate,seed,arm,trained);m.check_span=part==-1
    anchors=json.loads((HERE.parent/'ambiguity_1224/results/anchors.json').read_bytes())
    targets=[[17,24,c] for c in (34,35)]
    refs=[{r['y']:r for r in anchors if r['seed']==seed and r['query']==q} for q in targets]
    items=[[v,24,34] for v in (19,16,18)]+[[17,v,35] for v in (26,25,27)]
    assert all(r['source']==items[i*3] for i,d in enumerate(refs) for r in d.values())
    tests=[*targets,*items,*prior.OLD]
    start=max(0,part);cases=pairs()[start:start+8]
    batches=[];times=[]
    for mode in (('disabled','unique') if part==-1 else ('unique','duplicate','replay')):
        guard()
        if (HERE/'STOP').exists():raise SystemExit('STOP')
        seq=[0,1,0 if mode=='replay' else 2]
        order=[3*((i+cue)%2)+seq[i//2] for i in range(6)]
        def train(x):return (x[0],x[1],x[0]) if mode=='duplicate' else x
        labels=[train(a)+train(b) for a,b in cases]
        batch,timing=run_batch(m,refs,items,tests,order,labels,mode!='disabled',part==-1)
        batches.append(dict(**batch,mode=mode,order=order));times.append(timing)
    m.check();guard();dest.mkdir()
    doc=dict(seed=seed,cue=cue,part=part,tests=tests,items=items,identity=m.meta,spec=m.spec,
             projection=m.projection,batches=batches,pinvGap=m.max_diff)
    prior.dump(dest/'trace.json.gz',doc)
    prior.dump(dest/'time.json',dict(batches=times,fit=m.fit_ns,projection=m.ns,span=m.span_ns))
    print('completed',seed,cue,part,flush=True)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    p=cli();p.add_argument('cue',type=int,choices=(34,35));p.add_argument('part',type=int,choices=(-1,0,8,16))
    run(**vars(p.parse_args()))
