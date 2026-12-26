"""Preflight on training inputs. Never use a response label in the solver."""
from time import perf_counter_ns as clock
import numpy as np
from calibrate import ctx,net,prior,build,init,common,questions,forward,blind,fingerprint,stop,ARMS,OPTIONS


def exercise(p,w,u,inputs):
    q=np.asarray(inputs)[:,None,:];batch=blind(q)
    def run(b,mode):return ctx.run(p,w,'cue',u,b,True,mode=mode)
    pre=run(batch,'off')
    native=net.forward(p,batch,mode='off',tick=stop)
    assert np.array_equal(pre['scores'],native['scores'])
    assert np.array_equal(pre['scores'][:,0],forward(p,inputs)[0])
    start=fingerprint(net.start(p,len(inputs)))
    assert start==fingerprint(pre['state'])
    mask=np.ones(q.shape[:2],int)
    def write(fake,mode):
        return run((q,mask,mask*fake,mask,1,OPTIONS),mode)
    active=write(1,'exact');other=write(4,'exact');disabled=write(1,'off')
    assert np.array_equal(active['scores'],other['scores']) and np.array_equal(active['scores'],disabled['scores'])
    assert start==fingerprint(disabled['state'])
    states=[fingerprint(r['state']) for r in (active,other)]
    assert len(set([start,*states]))==3
    return dict(scores=pre['scores'][:,0].tolist(),first=active['scores'][:,0].tolist(),
                initial=start,updated=states)


def check(dest,base,gate,seed,trained):
    begin=clock();p,w,u,meta=init(base,gate,seed,trained)
    new,old=questions(seed);inputs=new+old
    original=exercise(p,w,u,inputs)
    arms={};times={}
    for arm in ARMS:
        start=clock();adjusted,info=build(p,seed,arm,verify=True);times[arm]=clock()-start
        post=exercise(adjusted,w,u,inputs)
        assert all(post[k]==original[k] for k in ('initial','updated'))
        assert fingerprint(adjusted)==info['endpoint']!=meta['shared']
        ctx.unchanged(meta,p,w,u)
        assert original==exercise(p,w,u,inputs)
        arms[arm]=dict(**info,actual=post)
    stop();dest.mkdir(parents=True,exist_ok=False)
    prior.dump(dest/'check.json',dict(identity=meta,original=original,arms=arms))
    prior.dump(dest/'time.json',dict(ns=clock()-begin,withGradientChecks=times))
    print('checked',seed,flush=True)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    check(**vars(common().parse_args()))
