"""Causal and numerical checks on training rows only. No checkpoint is saved."""
import argparse,json,math
from pathlib import Path
from time import perf_counter_ns
from hashlib import sha256
import numpy as np
from link import net,fit,objective,connected,batch,forward,stop,EX
from fit import fingerprint,prior,fast190
from schedule import schedule,SEEDS

VALUES=('m2.values','m4.values')
EPS=1e-5


def reference(seed):
    store=EX/'results';key=f'{seed}-base/train.json';raw=(store/key).read_bytes().replace(b'\r\n',b'\n')
    assert sha256(raw).hexdigest()==json.loads((store/'records.json').read_bytes())[key]
    return json.loads(raw)


def outcome(r):
    return {k:fingerprint(r[k]) for k in ('keys','state','anchors')}|{
        k:fingerprint({k:r[k]}) for k in ('scores','hidden','source')}


def evidence(a,b,row):
    def signatures(r):
        g=r['grad']
        return dict(nonvalue=fingerprint({k:v for k,v in g.items() if k not in VALUES}),
                    outside=fingerprint({k:np.delete(g[k],row,axis=0) for k in VALUES}),
                    forward=outcome(r),loss=r['loss'],details=r['details'],stats=r['stats'])
    return [signatures(a),signatures(b)]


def check_equal(a,b):
    assert outcome(a)==outcome(b) and a['loss']==b['loss'] and a['details']==b['details'] and a['stats']==b['stats']
    ga,gb=a['grad'],b['grad'];assert ga.keys()==gb.keys()
    assert all(ga[k].tobytes()==gb[k].tobytes() for k in ga if k not in VALUES)


def altered(inputs,column):
    x,source,y,writable,n,options=inputs;new=y.copy();new[:2,column]=new[:2,column]%4+1
    return x,source,new,writable,n,options


def time_check(p,rows,a,b):
    data=batch(rows);run=connected();native=objective.adapted(net)
    now=run(p,altered(data,0),mode='exact',tick=stop)
    future=run(p,altered(data,1),mode='exact',tick=stop)
    # The native anchor archive contains the unused second label, so compare
    # its first segment only. The scores and all state must match in full.
    for k in ('hidden','scores','source'):assert np.array_equal(future[k],b[k])
    assert fingerprint(future['state'])==fingerprint(b['state']) and fingerprint(future['keys'])==fingerprint(b['keys'])
    assert all(np.array_equal(future['anchors'][k][:,:1],b['anchors'][k][:,:1]) for k in b['anchors'])
    assert np.array_equal(now['scores'][:,0],a['scores'][:,0]) and fingerprint(now['state'])!=fingerprint(a['state'])
    assert all(all(np.array_equal(now['state'][k][2],a['state'][k][2]) for k in a['state'] if k.startswith(l)) for l in ('m2.','m4.'))
    off=native(p,data,mode='off',grad=True,tick=stop);test=run(p,data,mode='off',grad=True,tick=stop)
    check_equal(off,test);assert fingerprint(off['grad'])==fingerprint(test['grad'])
    assert fingerprint(net.start(p,3))==fingerprint(off['state'])
    for k in a['state']:assert np.array_equal(a['state'][k][2],off['state'][k][2])
    # Read the first event with no receipt or query supplied.
    x,src,y,w,n,options=data;z=np.zeros((3,1),int)
    blind=net.forward(p,(x[:,:1],src[:,:1],z+1,z,0,options),mode='off',tick=stop)['scores']
    first=a['scores'][:,:1];err=float(np.max(np.abs(blind-first)))
    assert err<=1e-4 and np.array_equal(blind.argmax(-1),first.argmax(-1))
    return dict(firstError=err,blind=blind[:,0].tolist(),changed=now['scores'].tolist(),future=future['scores'].tolist(),
        futureState=fingerprint(future['state']),changedState=fingerprint(now['state']),offState=fingerprint(off['state']),
        offGrad=[fingerprint(r['grad']) for r in (off,test)],offScores=off['scores'].tolist())


def reconstruction(p,key,labels):
    # d(0.15 * mean reconstruction CE)/d(values) in ordinary NumPy, including
    # duplicate indices and the normalization epsilon from the original core.
    value=p[key];decode=p[key.replace('values','decode')];grad=np.zeros_like(value)
    for row in labels:
        x=value[row];scale=math.sqrt(float(x@x)+1e-6);z=(x/scale)@decode
        prob=np.exp(z-z.max());prob/=prob.sum();prob[row-1]-=1
        back=decode@prob
        grad[row]+=(back/scale-x*(x@back)/scale**3)*(.15/len(labels))
    return grad


def gradient_row(a,b,key,row):
    diff=b['grad'][key]-a['grad'][key];assert np.isfinite(diff).all()
    assert not np.any(diff[:row]) and not np.any(diff[row+1:])
    return diff[row].astype(np.float64)


def numerical(p,data,anchors,key,row,direction):
    run=objective.adapted(net);samples=[]
    for sign in (-1,1):
        stop();new=dict(p);new[key]=p[key].copy();new[key][row]+=sign*EPS*direction
        frozen=run(new,data,constant=anchors,mode='exact',tick=stop)
        live=run(new,data,mode='exact',tick=stop)
        assert frozen['details']['reconstruct']==live['details']['reconstruct']
        samples.append([frozen['loss'],live['loss'],live['details']['task']])
    return samples


def trial(seed,cue,y,p,d,step,rows):
    stop();data=batch(rows);row=y+1
    a=fit.forward(p,rows,'exclude');b=forward(p,rows,True);check_equal(a,b)
    facts=time_check(p,rows,a,b);fp32={k:gradient_row(a,b,k,row) for k in VALUES}
    record=dict(step=step,receipt=y,rows=rows,loss=a['loss'],details=a['details'],scores=a['scores'].tolist(),
                singleEvidence=evidence(a,b,row),timing=facts,layers={})
    del a,b
    a=forward(d,rows,False);b=forward(d,rows,True);check_equal(a,b)
    record['doubleEvidence']=evidence(a,b,row)
    record['doubleLoss']=a['loss'];record['doubleTask']=a['details']['task']
    for key in VALUES:
        layer=int(key[1]);g=a['grad'][key][row];live=b['grad'][key][row];inc=gradient_row(a,b,key,row)
        recon=reconstruction(d,key,data[2][:,0]);err=float(np.max(np.abs(recon-a['grad'][key])))
        assert err<=1e-10,err
        length=float(np.linalg.norm(inc));unit=inc/length if length else np.eye(net.K)[0]
        rng=np.random.default_rng(seed+100*cue+10*y+layer);rnd=rng.standard_normal(net.K);rnd/=np.linalg.norm(rnd)
        checks=[]
        for direction in (unit,rnd):
            samples=numerical(d,data,a['anchors'],key,row,direction)
            estimate=(np.array(samples[1])-samples[0])/(2*EPS)
            analytic=np.array([v@direction for v in (g,live,inc)])
            gap=float(np.max(np.abs(estimate-analytic)));assert gap<=1e-7,(key,gap)
            checks.append(dict(direction=direction.tolist(),samples=samples,estimate=estimate.tolist(),analytic=analytic.tolist(),error=gap))
        record['layers'][str(layer)]=dict(reconstructionError=err,original=g.tolist(),auxiliary=recon[row].tolist(),
              connected=live.tolist(),added=inc.tolist(),single=fp32[key].tolist(),checks=checks)
    return record


def run(dest,seed,cue):
    stop();begin=perf_counter_ns();fast190.enable();ref=reference(seed)
    p,curve=prior.train(seed);scores,n=fit.old(p);sig=fingerprint(p)
    assert ref['finish'][0]==sig and n>=15 and curve==ref['warm'] and scores==ref['old']
    d={k:v.astype(np.float64) for k,v in p.items()};initial=fingerprint(d)
    for v in d.values():v.flags.writeable=False
    lessons=schedule(seed);trials=[]
    for y in range(4):
        i=next(i for i,(a,b,o) in enumerate(lessons) if a[1][0]==16 and a[1][2]==cue and a[2]==y)
        trials.append(trial(seed,cue,y,p,d,i+1,lessons[i]))
    assert sig==fingerprint(p) and initial==fingerprint(d)
    stop();dest.mkdir(parents=True,exist_ok=False)
    prior.dump(dest/'trace.json.gz',dict(seed=seed,cue=cue,initial=sig,double=initial,after=[fingerprint(p),fingerprint(d)],old=n,trials=trials))
    prior.dump(dest/'time.json',dict(ns=perf_counter_ns()-begin))
    print(seed,cue,'verified',len(trials),'training batches',flush=True)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('dest',type=Path);a.add_argument('seed',type=int,choices=SEEDS)
    a.add_argument('cue',type=int,choices=(34,35));run(**vars(a.parse_args()))
