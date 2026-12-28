"""One bit per answer. Distinguish feedback and object-inspection budgets."""
from pathlib import Path
from itertools import combinations
import sys
from train import (read,save,fit_model,graph,compress,forward,np,items,CASES,METHODS,ROOT,digest)
from calibration_1306.probe import network,swap,project,recall


def select(bank,n,oracle,method):
    live=np.arange(len(bank))
    hist=[]
    budget=8 if method=='effort' else 16
    for turn in range(16 if method=='long' else 8):
        if len(live)<2 or not budget:
            break
        size=n if method in ('single','long') or budget<2 else bank.shape[1]
        count=bank[live,:size].sum(axis=0)
        priority=np.minimum(count,len(live)-count)
        addr=int(priority.argmax())
        if priority[addr]==0:
            break
        y=oracle(addr,turn)
        live=live[bank[live,addr]==y]
        budget-=1+int(addr>=n)
        hist.append([addr,y,len(live)])
    return live.tolist(),hist


def trial(w,j,t,weights,prior):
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
    n=len(q)
    answers=tab[project(w,truth,q)]
    pair=project(w,maps,q)
    triples=project(w,maps,items(w,3))
    rows,cols=np.array(list(combinations(range(n),2))).T
    results={}
    for source,methods in ((nn,('single','effort','long','joint')),(tab,('table','full'))):
        pred=source[pair]
        assert set(np.unique(pred))<={0,1}
        bank=np.column_stack([pred,pred[:,rows]^pred[:,cols]]).astype(np.int8)
        test=source[triples]
        for method in methods:
            sessions={}
            for k,case in enumerate(CASES):
                def oracle(ix,turn):
                    v=answers[k]
                    value=v[ix] if ix<n else v[rows[ix-n]]^v[cols[ix-n]]
                    return int(value)^int(k==2 and turn==0)
                if method=='full':
                    hist=[]
                    keep=np.flatnonzero((pred==answers[k]).all(1)).tolist()
                else:
                    keep,hist=select(bank,n,oracle,method)
                cost=n if method=='full' else sum(1+int(ix>=n) for ix,_,_ in hist)
                log=dict(live=keep,log=hist,now=recall(test,keep))
                if prior and method=='single':
                    assert all(prior[case][key]==v for key,v in log.items())
                sessions[case]=dict(**log,cost=cost,bits=n if method=='full' else len(hist))
            results[method]=sessions
    return dict(mass=masses.tolist(),events=results)


def run(dest,seed,fit):
    params,trace=fit_model(int(seed))
    out={}
    folder=ROOT.parent/'calibration_1306/results'
    key=seed+'.json.gz'
    assert digest(folder/key)==read(folder/'records.json')[key]
    old=read(folder/key)['rows']
    for width,seq in fit.items():
        w=int(width)
        weights=network(w,params['relative'])
        out[width]=[trial(w,j,t,weights,old[width][j]['events']['active'] if width in old else None)
                    for j,t in enumerate(seq)]
    save(dest,key,dict(trace=trace,rows=out))
    print('Measured two budgets',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,fit=sys.argv[1:]
    run(Path(dest),seed,read(Path(fit)))
