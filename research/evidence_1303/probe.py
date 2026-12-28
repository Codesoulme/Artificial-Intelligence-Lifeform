"""Score both answer pools explicitly. Direct scoring never sees repaired links."""
from pathlib import Path
import sys
from train import np,read,save,objects,features,learn,snapshot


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


def measure(x,links,rows,models):
    groups=[[],[]]
    for code,v in rows:
        groups[v].append(features(x,links,code))
    result={}
    for name,w in models.items():
        result[name]=[float(1/(1+np.exp(-max(np.dot(row,w) for row in g)))) if g else 0. for g in groups]
    return result


def run(dest,seed,fit):
    params,trace=learn(int(seed))
    snaps={}
    for n,t in enumerate(fit['snap']):
        for k,case in enumerate(t['kinds'],1):
            for q,s in enumerate(case['query']):
                x=sum(1<<i for i,j in enumerate(t['links']) if s>>j&1)
                snaps[f'{n}/{k}/{q}']=[measure(x,t['links'],snapshot(case,q,m),params) for m in range(8)]
    noise={}
    for width,tasks in fit['noise'].items():
        for j,t in enumerate(tasks):
            rows=list(zip(objects(int(width)),t['mem']))
            for f,p in enumerate(t['maps']):
                valid=repairs(p)
                noise[f'{width}/{f}/{j}']=[dict(direct=measure(x,p,rows,params),
                    repaired=[measure(x,h,rows,params) for h in valid]) for x in t['order'][0]]
    save(dest,seed+'.json.gz',dict(snap=snaps,noise=noise,trace=trace))
    print('Evaluated evidence heads',seed,trace)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,fit=sys.argv[1:]
    run(Path(dest),seed,read(Path(fit)))
