"""One genuine receipt per individual. The control switches both learned projections off."""
import argparse
from pathlib import Path
from time import perf_counter_ns as clock
import numpy as np
from project import net,prior,load,read,run,zeros,fingerprint,blind,stop,TRAINED,SEEDS,learn
from train import resume
from pool import OPTIONS


def batch(p,w,arm,proj,cue,first,ref):
    items=[((16+i//4,24+i%4,cue),y) for i in (first,first+1) for y in range(4)]
    q=np.array([[s] for s,_ in items]);y=np.array([y for _,y in items])
    tests=np.array([[s,(a^2,b,c),(a,b^2,c),*prior.OLD] for s,_ in items for a,b,c in [s]])
    def teach(x,y,state,params):
        one=np.ones(x.shape[:2],int)
        return run(p,w,arm,params,(x,one,y[:,None]+1,one,1,OPTIONS),state=state)['state']
    def ask(x,state,params,fake=1):
        a,b,d,e,f,g=blind(x)
        r=run(p,w,arm,params,(a,b,d*fake,e,f,g),state=state,mode='off')
        assert all(np.array_equal(r['state'][k],v) for k,v in state.items())
        return r['scores']
    times=[];start=net.start(p,8);zero=zeros();initial=fingerprint(start);state={};other={}
    try:
        now=clock();pred=ask(q,start,proj);times.append(clock()-now)
        now=clock();before=ask(tests,start,proj);times.append(clock()-now)
        now=clock();state=teach(q,y,start,proj);times.append(clock()-now)
        mark=fingerprint(state);assert mark!=initial==fingerprint(start)
        now=clock();after=ask(tests,state,proj);times.append(clock()-now)
        assert np.array_equal(after,ask(tests,state,proj,4))
        assert mark==fingerprint(state)
        other=teach(q,y,start,zero);assert fingerprint(other)==mark
        off=ask(tests,other,zero)
        assert all(not np.shares_memory(v,start[k]) for k,v in state.items())
        j=(first//2+cue)%8;sl=slice(j,j+1);single=net.start(p,1)
        one=ask(q[sl],single,proj);written=teach(q[sl],y[sl],single,proj)
        alone=ask(tests[sl],written,proj)
        gaps=[learn.match(pred,before[:,:1]),learn.match(alone,after[sl]),learn.match(one,pred[sl])]
        rows=[]
        for i,(s,label) in enumerate(items):
            r=ref[s,label]
            def sig(z):return fingerprint({k:v[i:i+1] for k,v in z.items()})
            assert r['initial']==sig(start) and r['updated']==sig(state)
            assert tests[i].tolist()==r['queries']
            for z,key in ((pred[i,0],'prediction'),(before[i],'frozen'),(off[i],'after')):
                gaps.append(learn.match(z,np.array(r[key])))
            rows.append(dict(question=s,receipt=label,initial=sig(start),updated=sig(state),
                             prediction=pred[i,0].tolist(),queries=tests[i].tolist(),frozen=before[i].tolist(),
                             disabled=off[i].tolist(),after=after[i].tolist()))
        return dict(rows=rows,checked=j,start=first,diff=max(gaps),storage=sum(v.nbytes for v in state.values())//8),times
    finally:
        for d in (start,state,other):
            for v in d.values():v.fill(0)


def evaluate(dest,base,gate,seed,arm,trained,cue,first):
    p,w,meta=load(base,gate,seed,arm);proj,_,_=resume(trained,meta,96);stamp=fingerprint(proj)
    for a in proj.values():a.flags.writeable=False
    doc=read(f'{seed}-{arm}-c{cue}/trace.json.gz')
    assert doc['gate']==meta['gate'] and doc['shared']==meta['shared']
    ref={(tuple(r['question']),r['receipt']):r for b in doc['batches'] for r in b['rows']}
    assert len(ref)==64
    data=[];times=[]
    for i in (first,first+2):
        stop();r,t=batch(p,w,arm,proj,cue,i,ref);data.append(r);times.append(t)
    assert fingerprint(p)==meta['shared'] and fingerprint({'w':w})==meta['gate'] and fingerprint(proj)==stamp
    stop();dest.mkdir(parents=True,exist_ok=False)
    prior.dump(dest/'trace.json.gz',dict(**meta,method=arm,cue=cue,projection=stamp,batches=data))
    prior.dump(dest/'time.json',times);print('tested',seed,arm,cue,first,flush=True)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ('dest','base','gate'):cli.add_argument(k,type=Path)
    cli.add_argument('seed',type=int,choices=SEEDS);cli.add_argument('arm',choices=TRAINED)
    cli.add_argument('trained',type=Path);cli.add_argument('cue',type=int,choices=(34,35))
    cli.add_argument('first',type=int,choices=(0,4,8,12))
    evaluate(**vars(cli.parse_args()))
