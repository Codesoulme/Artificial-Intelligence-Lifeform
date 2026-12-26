"""One write and a matched no-write control, including the original teaching pairs."""
from pathlib import Path
from time import perf_counter_ns as clock
import numpy as np
from margin import net,ctx,prior,init,history,learn,fingerprint,blind,stop,OPTIONS,common,ARMS
from fit_margin import resume


def batch(p,w,proj,cue,first,ref):
    items=[((16+i//4,24+i%4,cue),y) for i in (first,first+1) for y in range(4)]
    q=np.array([[s] for s,_ in items]);y=np.array([[y+1] for _,y in items])
    tests=np.array([[s,(a^2,b,c),(a,b^2,c),*prior.OLD,(a^1,b,c),(a,b^1,c)] for s,_ in items for a,b,c in [s]])
    def write(x,y,state,enable):
        one=np.ones(x.shape[:2],int)
        return ctx.run(p,w,'cue',proj,(x,one,y,one,1,OPTIONS),True,state=state,mode='exact' if enable else 'off')['state']
    def ask(x,state,fake=1):
        a,b,d,e,f,g=blind(x)
        r=ctx.run(p,w,'cue',proj,(a,b,d*fake,e,f,g),True,state=state,mode='off')
        assert all(np.array_equal(r['state'][k],v) for k,v in state.items())
        return r['scores']
    times=[];single=written=state=disabled={};start=net.start(p,8);initial=fingerprint(start)
    try:
        now=clock();pred=ask(q,start);times.append(clock()-now)
        now=clock();before=ask(tests,start);times.append(clock()-now)
        now=clock();state=write(q,y,start,True);times.append(clock()-now)
        mark=fingerprint(state);assert mark!=initial==fingerprint(start)
        now=clock();after=ask(tests,state);times.append(clock()-now)
        assert np.array_equal(after,ask(tests,state,4))
        disabled=write(q,y,start,False)
        assert fingerprint(disabled)==initial and np.array_equal(before,ask(tests,disabled))
        assert mark==fingerprint(state) and all(not np.shares_memory(v,start[k]) for k,v in state.items())
        j=(first//2+cue)%8;sl=slice(j,j+1);single=net.start(p,1)
        one=ask(q[sl],single);written=write(q[sl],y[sl],single,True)
        alone=ask(tests[sl],written)
        gaps=[learn.match(pred,before[:,:1]),learn.match(alone,after[sl]),learn.match(one,pred[sl])]
        rows=[]
        for i,(s,label) in enumerate(items):
            r=ref[s,label]
            def sig(z):return fingerprint({k:v[i:i+1] for k,v in z.items()})
            assert r['initial']==sig(start)==sig(disabled) and r['updated']==sig(state)
            assert tests[i,:19].tolist()==r['queries']
            for z,key in ((pred[i,0],'prediction'),(before[i,:19],'frozen')):
                gaps.append(learn.match(z,np.array(r[key])))
            rows.append(dict(question=s,receipt=label,initial=sig(start),updated=sig(state),disabled=sig(disabled),
                             prediction=pred[i,0].tolist(),queries=tests[i,:19].tolist(),frozen=before[i,:19].tolist(),
                             after=after[i,:19].tolist(),near=tests[i,19:].tolist(),pre=before[i,19:].tolist(),
                             post=after[i,19:].tolist()))
        return dict(rows=rows,checked=j,start=first,diff=max(gaps),storage=sum(v.nbytes for v in state.values())//8),times
    finally:
        for d in (start,state,disabled,single,written):
            for v in d.values():v.fill(0)


def evaluate(dest,base,gate,seed,trained,arm,updated,cue,first):
    p,w,_,meta=init(base,gate,seed,trained)
    proj,_,_=resume(updated,meta,arm,96);stamp=fingerprint(proj)
    for a in proj.values():a.flags.writeable=False
    doc=history(seed,cue);assert all(doc[k]==v for k,v in meta.items())
    ref={(tuple(r['question']),r['receipt']):r for b in doc['batches'] for r in b['rows']}
    data=[];times=[]
    for i in (first,first+2):
        stop();r,t=batch(p,w,proj,cue,i,ref);data.append(r);times.append(t)
    assert fingerprint(p)==meta['shared'] and fingerprint({'w':w})==meta['gate'] and fingerprint(proj)==stamp
    stop();dest.mkdir(parents=True,exist_ok=False)
    prior.dump(dest/'trace.json.gz',dict(**meta,method=arm,cue=cue,endpoint=stamp,batches=data))
    prior.dump(dest/'time.json',times);print('tested',seed,arm,cue,first,flush=True)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=common();cli.add_argument('arm',choices=ARMS);cli.add_argument('updated',type=Path)
    cli.add_argument('cue',type=int,choices=(34,35));cli.add_argument('first',type=int,choices=(0,4,8,12))
    evaluate(**vars(cli.parse_args()))
