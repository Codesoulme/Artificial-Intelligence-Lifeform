"""Filter correspondences using only answers to chosen pair questions."""
from pathlib import Path
from itertools import combinations
import sys
from train import (read,save,fit_model,graph,compress,forward,np,items,CASES,METHODS)


def network(w,params):
    codes=items(w,2)+items(w,3)
    chunks=[]
    for i in range(0,len(codes),24):
        f,z=compress(graph(codes[i:i+24],list(range(w)),codes,'relative'),'relative')
        logits,_=forward(f,z,params)
        chunks.append((1/(1+np.exp(-logits))).reshape(-1,len(codes)))
    weights=np.vstack(chunks)
    cut=len(items(w,2))
    weights[:cut,cut:]=0.
    weights[cut:,:cut]=0.
    return weights


def swap(p,i,j):
    z=p.copy()
    z[i],z[j]=z[j],z[i]
    return z


def project(w,maps,tests):
    z=np.asarray(maps)
    x=(np.array(tests)[:,None]>>np.arange(w))&1
    return (1<<z)@x.T


def acquire(pred,oracle,method):
    live=np.arange(len(pred))
    history=[]
    if method=='trust':
        return [0],history
    if method=='silent':
        return live.tolist(),history
    used=set()
    for turn in range(8):
        if len(live)<2:
            break
        if method=='random':
            ix=turn
        else:
            a=(pred[live]==0).sum(0)
            b=(pred[live]==1).sum(0)
            priority=np.minimum(a,b)
            if used:
                priority[list(used)]=0
            ix=int(priority.argmax())
            if not priority[ix]:
                break
        y=oracle(ix,turn)
        live=live[pred[live,ix]==y]
        history.append([ix,y,len(live)])
        used.add(ix)
    return live.tolist(),history


def recall(test,live):
    if not live:
        return [-4]*test.shape[1]
    view=test[live]
    return np.where((view[0]>=0)&(view==view[0]).all(0),view[0],-4).tolist()


def trial(w,j,t,weights):
    codes=items(w,2)+items(w,3)
    tab=np.full(1<<w,-3,dtype=int)
    tab[t['codes']]=t['values']
    masses=weights@np.column_stack([tab[codes]==y for y in (0,1)])
    nn=np.full_like(tab,-4)
    for y in (0,1):
        a,b=masses[:,y],masses[:,1-y]
        nn[codes]=np.where((a>=.9)&(a<=1.1)&(b<=.1),y,nn[codes])
    p=t['visible']
    maps=[p]+[swap(p,i,k) for i,k in combinations(range(w),2)]
    a,b,c,d=t['change']
    changed=swap(p,a,b)
    truth=[p,changed,changed,swap(changed,c,d)]
    q=t['questions']
    target=items(w,3)
    answers=tab[project(w,truth,q)].tolist()
    pair=project(w,maps,q)
    triples=project(w,maps,target)
    result={}
    order=[j%2,1-j%2,2,3]
    for method in METHODS:
        reader=tab if method=='table' else nn
        pred=reader[pair]
        test=reader[triples]
        sessions={}
        for k in order:
            def oracle(ix,turn):
                return answers[k][ix]^int(k==2 and turn==0)
            keep,hist=acquire(pred,oracle,method)
            sessions[CASES[k]]=dict(live=keep,log=hist,now=recall(test,keep))
        first=CASES[order[0]]
        sessions[first]['later']=recall(test,sessions[first]['live'])
        sessions[first]['shared']=recall(test,sessions[CASES[order[1]]]['live'])
        result[method]=sessions
    return dict(mass=masses.tolist(),events=result)


def run(dest,seed,fit):
    params,trace=fit_model(int(seed))
    out={}
    for width,seq in fit.items():
        w=int(width)
        weights=network(w,params['relative'])
        out[width]=[trial(w,j,t,weights) for j,t in enumerate(seq)]
    save(dest,seed+'.json.gz',dict(trace=trace,rows=out))
    print('Calibrated',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,fit=sys.argv[1:]
    run(Path(dest),seed,read(Path(fit)))
