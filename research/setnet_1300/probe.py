"""Assess a shared response predictor on synthetic sequences."""
from pathlib import Path
import sys
from train import read,save,objects,features,map_to,fit_model,forward,truth,permutations,np


def decide(p):
    return int(p>=.9) if p<=.1 or p>=.9 else None


def evaluate_task(t,noise,weights):
    links=t['maps'][noise]
    mem=t['mem']
    w=len(links)
    base=objects(w)
    valid=[p for p in permutations(range(w)) if sum(a!=b for a,b in zip(p,links))<=1]
    log=[]
    local={}
    for stage,order in enumerate(t['order']):
        for x in order:
            personal=local.get(x)
            personal_flags=[float(personal==0),float(personal==1),1.]
            z=np.array([features(x,links,mem)])
            inv=z.copy()
            inv[:,:,4]*=-1
            prob=forward(np.concatenate([z,z,inv]),np.array([personal_flags,[0.,0.,1.],personal_flags]),weights)[0]
            candidates={mem[base.index(map_to(x,p))] for p in valid} if x in base else set()
            enum=personal if personal is not None else next(iter(candidates)) if len(candidates)==1 else None
            direct=local.get(x,mem[base.index(x)] if x in base else None)
            actions=dict(net=decide(prob[0]),blind=decide(prob[1]),inverse=decide(prob[2]),
                         force=int(prob[0]>=.5),personal=personal,enum=enum,direct=direct)
            reply=None
            if stage==1 and x in (t['change'],t['new']):
                reply=truth(t,x,stage)
                local[x]=reply
            log.append(dict(x=x,prob=prob.tolist(),actions=actions,reply=reply))
    return log


def run(dest,seed,fit):
    weights,trace=fit_model(int(seed))
    rows={}
    for w,tasks in fit.items():
        for noise in range(3):
            for j,t in enumerate(tasks):
                rows[f'{w}/{noise}/{j}']=evaluate_task(t,noise,weights)
    save(dest,seed+'.json.gz',dict(trace=trace,rows=rows))
    print('Trained response predictor',seed,trace)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,fit=sys.argv[1:]
    run(Path(dest),seed,read(Path(fit)))
