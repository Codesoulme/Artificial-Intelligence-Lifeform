"""Frozen learned reader. The query and links are the only alignment input."""
from pathlib import Path
import sys
from train import PRIOR,read,save,digest,fit_model,counts,forward,features,objects,map_to,snapshot,np


def verify(seed,weights,trace):
    for name in ('fit.json',seed+'.json.gz'):
        assert digest(PRIOR/name)==read(PRIOR/'records.json')[name]
    prior=read(PRIOR/(seed+'.json.gz'))
    assert prior['trace']['loss']==trace['loss']
    tasks=read(PRIOR/'fit.json')['8']
    delta=[]
    for j,t in enumerate(tasks):
        z=np.array([features(x,t['maps'][0],t['mem']) for x in t['order'][0]])
        p=forward(counts(z,8),np.tile([0.,0.,1.],(len(z),1)),weights)[0]
        old=[e['prob'][0] for e in prior['rows'][f'8/0/{j}'][:len(z)]]
        delta.extend(abs(p-old).tolist())
    assert len(delta)==1392 and max(delta)<1e-10
    return max(delta)


def predict(links,x,rows,weights):
    mapped=map_to(x,links)
    exact={v for k,v in rows if k==mapped}
    match=next(iter(exact)) if len(exact)==1 else None
    size=x.bit_count()
    z=[]
    for y,answer in rows:
        both=(mapped&y).bit_count()
        m=y.bit_count()
        z.append([(4-size-m+both)/4,(m-both)/4,(size-both)/4,both/4,2*answer-1,1.])
    p,state=forward(np.array([z]),np.array([[0.,0.,1.]]),weights)
    att=state[3][0]
    top=rows[int(np.argmax(att>=max(att)-1e-10))][1]
    net=int(p[0]>=.9) if p[0]>=.9 or p[0]<=.1 else None
    return dict(p=float(p[0]),mass=float(sum(v for v,r in zip(att,rows) if r[0]==mapped)),
                peak=float(max(att)),actions=dict(net=net,match=match,top=top))


def run(dest,seed,fit):
    weights,trace=fit_model(int(seed))
    gap=verify(seed,weights,trace)
    out={}
    for n,task in enumerate(fit):
        links=task['links']
        for k,case in enumerate(task['kinds'],1):
            for q,s in enumerate(case['query']):
                x=sum(1<<j for j,b in enumerate(links) if s>>b&1)
                out[f'{n}/{k}/{q}']=[predict(links,x,snapshot(case,q,m),weights) for m in range(8)]
    save(dest,seed+'.json.gz',dict(rows=out,gap=gap,trace=trace))
    print('Frozen snapshots',len(out)*8,gap)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,fit=sys.argv[1:]
    run(Path(dest),seed,read(Path(fit)))
