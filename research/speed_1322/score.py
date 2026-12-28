"""Compare decisions by conditional and realized costs on the same prefixes."""
from pathlib import Path
import time
import sys
from train import read,save,digest,ROOT,SEEDS,MAIN,NAMES,CASES,filter_all,np,decide,material


def evaluate(fit,root=ROOT/'results'):
    rows={}
    for seed in map(str,SEEDS):
        data=read(root/(seed+'.json.gz'))['records']
        for case,a,b,y,modes in material(fit):
            ref,_=filter_all(a,b,dict(rates=[.08],enter=.08,stay=.5),0.,modes)
            acts=dict(data[case]['acts'],exact=decide(ref).tolist())
            rows[seed+'/'+case]=dict(acts=acts,weight=np.mean(data[case]['weights'],axis=0).round(8).tolist())
    return rows


def measure(y,v,p):
    wrong=int(((y!=v)&(v>=0)).sum())
    defer=int((v<0).sum())
    risk=np.where(v<0,1,np.where(v==0,4*p,4*(1-p)))
    return dict(total=y.size,correct=y.size-wrong-defer,wrong=wrong,defer=defer,
                cost=4*wrong+defer,risk=round(float(risk.sum()),6))


def score(rows,fit):
    groups={}
    checks={}
    for case,a,b,y,modes in material(fit):
        p,_=filter_all(a,b,dict(rates=[.08],enter=.08,stay=.5),0.,modes)
        t=np.indices(y.shape)[0]
        masks=dict(all=t>=0,late=t>=64,tail=t>=128)
        if case.startswith('many'):
            masks.update(start=(t>=32)&(t%32<8),rest=(t>=32)&(t%32>=8))
        for seed in map(str,SEEDS):
            key=seed+'/'+case
            g=groups[key]={}
            for m,act in rows[key]['acts'].items():
                v=np.array(act)
                g[m]={name:measure(y[q],v[q],p[q]) for name,q in masks.items()}
    for seed in map(str,SEEDS):
        def risk(c,m,part='late'):
            return groups[seed+'/'+c][m][part]['risk']
        def total(m,cases):
            return sum(risk(c,m) for c in cases)
        for c in CASES[:2]:
            checks[seed+'/'+c]=risk(c,MAIN)-risk(c,'static')<=.01*6144
        for c in CASES[2:4]:
            checks[seed+'/'+c]=risk(c,MAIN,'tail')-risk(c,'exact','tail')<=.025*3072
        moving=CASES[2:]
        checks[seed+'/static']=total(MAIN,moving)<total('static',moving)
        checks[seed+'/switch']=total(MAIN,moving)-total('switch',moving)<=.005*6144*4
        checks[seed+'/equal']=total(MAIN,CASES)<total('equal',CASES)
    return dict(groups=groups,checks=checks,keep=all(checks.values()))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    start=time.perf_counter_ns()
    model=read((Path(sys.argv[2]) if len(sys.argv)>1 else ROOT/'results')/'fit.json')
    rows=evaluate(model,Path(sys.argv[2]) if len(sys.argv)>1 else ROOT/'results')
    doc=score(rows,model)
    duration=time.perf_counter_ns()-start
    if len(sys.argv)==1:
        root=ROOT/'results'
        assert rows==read(root/'decisions.json.gz') and doc==read(root/'score.json')
        assert all(digest(root/k)==v for k,v in read(root/'records.json').items())
    else:
        root=Path(sys.argv[1])
        save(root,'decisions.json.gz',rows)
        save(root,'score.json',doc)
        save(root,'score-time.json',dict(ns=duration))
    print('Checked response transfer',doc['keep'])
