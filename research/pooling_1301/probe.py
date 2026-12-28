"""Assess a shared response predictor on synthetic sequences."""
from pathlib import Path
import sys
from train import read,save,objects,features,map_to,fit_model,forward,truth,np,fit_mean,mean_forward,counts


def decide(p):
    return int(p>=.9) if p<=.1 or p>=.9 else None


def repairs(links):
    n=len(links)
    if len(set(links))==n:
        return [links]
    candidates=[]
    for i in range(n):
        for v in set(range(n))-set(links):
            trial=links.copy()
            trial[i]=v
            if len(set(trial))==n:
                candidates.append(trial)
    return candidates


def evaluate_task(t,noise,weights,mean):
    links=t['maps'][noise]
    mem=t['mem']
    w=len(links)
    base=objects(w)
    valid=repairs(links)
    log=[]
    local={}
    xs,flags=[],[]
    for stage,order in enumerate(t['order']):
        for x in order:
            personal=local.get(x)
            flags.append([float(personal==0),float(personal==1),1.])
            xs.append(features(x,links,mem))
            candidates={mem[base.index(map_to(x,p))] for p in valid} if x in base else set()
            enum=personal if personal is not None else next(iter(candidates)) if len(candidates)==1 else None
            direct=local.get(x,mem[base.index(x)] if x in base else None)
            actions=dict(personal=personal,enum=enum,direct=direct)
            reply=None
            if stage==1 and x in (t['change'],t['new']):
                reply=truth(t,x,stage)
                local[x]=reply
            log.append(dict(x=x,actions=actions,reply=reply))
    raw=np.array(xs)
    z=counts(raw,w)
    p=np.array(flags)
    zero=p.copy()
    zero[:,:2]=0
    inv=z.copy()
    inv[:,:,4]*=-1
    values=np.stack([forward(z,p,weights)[0],forward(z,zero,weights)[0],
                     forward(inv,p,weights)[0],mean_forward(raw,p,mean)[0],
                     mean_forward(z,p,mean)[0],forward(raw,p,weights)[0]],axis=1)
    assert np.isfinite(values).all()
    for entry,probs in zip(log,values):
        entry['prob']=probs.tolist()
        entry['actions'].update({m:decide(q) for m,q in zip(('net','blind','inverse','meanFreq','meanCount','attFreq'),probs)})
        entry['actions']['force']=int(probs[0]>=.5)
    return log


def run(dest,seed,fit):
    weights,trace=fit_model(int(seed))
    mean,mtrace=fit_mean(int(seed))
    trace['mean']=mtrace
    rows={}
    for w,tasks in fit.items():
        for noise in range(3):
            for j,t in enumerate(tasks):
                rows[f'{w}/{noise}/{j}']=evaluate_task(t,noise,weights,mean)
    save(dest,seed+'.json.gz',dict(trace=trace,rows=rows))
    print('Trained response predictor',seed,trace)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,fit=sys.argv[1:]
    run(Path(dest),seed,read(Path(fit)))
