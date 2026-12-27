"""T1230, derived from T1229. Two tasks, one live set of fast matrices. No target labels enter the forward pass."""
from pathlib import Path
from itertools import permutations
from time import perf_counter_ns as clock
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'holdout_1227'))
sys.path.insert(0,str(HERE.parent/'binding_1229'))
from projector import BoundReader,unit,SITES
from holdout import anchor,rank,stamp,net,prior,np,reset,fingerprint,cli,stop,learn


class Reader(BoundReader):
    # Keep the existing rank() interface: energy is now a binary personal-route flag.
    check_span=False
    span_ns=0
    max_diff=0.

    def read(self,x,state,fake=1):
        r,keys=super().read(x,state,fake)
        start=clock();cover=[];ranks=[]
        for k in SITES:
            d=state[k+'F1'].astype(float)-self.p[k+'F1']
            u,s,_=np.linalg.svd(d,full_matrices=False)
            keep=s>1e-5*s[:,:1]
            q=unit(keys[k]);amount=np.square(q@u)*keep[:,None,:]
            c=amount.sum(-1)
            assert np.isfinite(c).all() and c.min()>=0 and c.max()<=1+1e-10
            if self.check_span:
                projected=(q@d)@np.linalg.pinv(d,rcond=1e-5)
                err=float(abs(np.square(projected).sum(-1)-c).max())
                assert err<=1e-6
                self.max_diff=max(self.max_diff,err)
            cover.append(c);ranks.append(np.broadcast_to(keep.sum(-1)[:,None],c.shape))
        coverage=np.stack(cover,axis=-1)
        active=(coverage.mean(-1)>.99)&(r['scope']>.5)
        r.update(previousEnergy=r['energy'],coverage=coverage,dimensions=np.stack(ranks,axis=-1),
                 energy=np.repeat(active[:,:,None],2,axis=2).astype(float))
        self.span_ns+=clock()-start
        return r,keys


def guard():
    stop()
    if any((p/'STOP').exists() for p in (HERE,HERE/'results',HERE/'evidence',HERE.parent/'holdout_1227')):
        raise SystemExit('STOP')


def snapshot(r):
    return dict(rank=rank(r),**{k:r[k] for k in ('before','after','scope','value','energy','fraction','localEnergy','baseEnergy','baseScope','baseValue','coverage','dimensions','previousEnergy')})


def run_batch(m,refs,items,tests,order,labels,enabled,check):
    state=net.start(m.p,8)
    rows=[dict(initial=stamp(state,i),steps=[]) for i in range(8)]
    times=[];gap=0.
    try:
        for j,k in enumerate(order):
            guard();s=fingerprint(state)
            x=np.tile(np.array(items[k]),(8,1,1))
            start=clock();pred,_=m.read(x,state);pre=rank(pred);t1=clock()
            # Only after the blind prediction, obtain this step's receipt.
            y=np.array([[ys[k]+1] for ys in labels])
            changed=m.teach(x,y,state,enabled);t2=clock()
            control=m.teach(x,y%4+1,state,False)
            gap=max(gap,learn.match(control['scores'],changed['scores']))
            assert fingerprint(state)==s==fingerprint(control['state'])
            reset(control['state'])
            if check:
                alt=m.teach(x,y%4+1,state,enabled)
                assert np.array_equal(alt['scores'],changed['scores'])
                assert (fingerprint(alt['state'])==fingerprint(changed['state']))== (not enabled)
                reset(alt['state'])
            reset(state);state=changed['state'];mark=fingerprint(state)
            assert (mark!=s)==enabled
            q=np.tile(np.array(tests if j==5 else tests[:2]),(8,1,1))
            t3=clock();r,_=m.read(q,state);out=snapshot(r);t4=clock()
            if check:
                other,_=m.read(q[:,::-1].copy(),state,4)
                for key,val in snapshot(other).items():
                    gap=max(gap,float(abs(val[:,::-1]-out[key]).max()))
                assert gap<=1e-4 and np.array_equal(rank(other)[:,::-1].argmax(-1),out['rank'].argmax(-1))
            assert fingerprint(state)==mark and np.isfinite(out['rank']).all()
            for i,row in enumerate(rows):
                receipt=int(y[i,0])-1
                updated=stamp(state,i)
                if j==0:
                    old=refs[k//3][receipt]
                    assert row['initial']==old['initial']
                    if enabled:assert updated==old['updated']
                if not enabled:
                    assert updated==row['initial'] and np.array_equal(r['before'],r['after'])
                row['steps'].append(dict(item=k,pre=pre[i,0].tolist(),raw=pred['after'][i,0].tolist(),
                     receipt=receipt,source=changed['scores'][i,0].tolist(),updated=updated,
                     **{key:val[i].tolist() for key,val in out.items()}))
            times.append([t1-start,t2-t1,t4-t3])
        return dict(rows=rows,enabled=enabled,gap=gap,personalBytes=sum(a.nbytes for a in state.values())//8),times
    finally:reset(state)


def run(dest,base,gate,seed,arm,trained,cue,part):
    guard();assert arm=='cue'
    m=Reader(base,gate,seed,arm,trained)
    m.check_span=part==-1
    refs,lessons,queries=zip(*(anchor(seed,c) for c in (34,35)))
    items=lessons[0]+lessons[1]
    tests=[queries[0][0],queries[1][0],*items,*prior.OLD]
    assert tests[0][:2]==tests[1][:2] and len(tests)==24
    order=[3*((i+cue)%2)+i//2 for i in range(6)]
    doc=dict(projection=m.projection,identity=m.meta,spec=m.spec,seed=seed,cue=cue,items=items,tests=tests,order=order,part=part)
    cases=list(permutations(range(4),3));start=max(0,part)
    batches=[];times=[]
    for shift in (0,1):
        labels=[a+tuple((v+shift)%4 for v in a) for a in cases[start:start+8]]
        data,timing=run_batch(m,refs,items,tests,order,labels,part!=-1 or shift==1,part==-1)
        batches.append(data);times.append(timing)
    guard();m.check();dest.mkdir()
    prior.dump(dest/'trace.json.gz',dict(**doc,batches=batches,pinvGap=m.max_diff))
    prior.dump(dest/'time.json',dict(batches=times,fit=m.fit_ns,projection=m.ns,span=m.span_ns))
    print('completed',seed,cue,part,flush=True)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    p=cli();p.add_argument('cue',type=int,choices=(34,35));p.add_argument('part',type=int,choices=(-1,0,8,16))
    run(**vars(p.parse_args()))
