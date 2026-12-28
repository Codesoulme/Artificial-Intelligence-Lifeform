"""Compare decisions by conditional and realized costs on the same prefixes."""
from pathlib import Path
import time
import sys
from train import read,save,digest,ROOT,SEEDS,MAIN,NAMES,CASES,np,decide,material,targets,events


def evaluate(fit,root=ROOT/'results'):
    rows={}
    for seed in map(str,SEEDS):
        data=read(root/(seed+'.json.gz'))['records']
        for case,a,b,y in material(fit):
            _,ref=targets(a,b,y,CASES[case])
            acts=dict(data[case]['acts'],exact=decide(ref).tolist())
            rows[seed+'/'+case]=dict(acts=acts,weight=data[case]['weights'])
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
    key,step,write=map(np.array,zip(*events()))
    write=write.astype(bool)
    masks=dict(all=write,rare=write&(key==3),delay=~write)
    last=int(np.flatnonzero(write&(key==3)&(step==2))[0])
    for case,a,b,gold in material(fit):
        y,p=targets(a,b,gold,CASES[case])
        for seed in map(str,SEEDS):
            name=seed+'/'+case
            g=groups[name]={}
            for m,act in rows[name]['acts'].items():
                v=np.array(act)
                g[m]={k:measure(y[q],v[q],p[q]) for k,q in masks.items()}
                old=v[last]
                now=v[~write][0]
                g[m]['revision']=dict(changed=int((old!=now).sum()),
                    fixed=int(((old==1-y[last])&(now==y[last])).sum()),
                    spoiled=int(((old==y[last])&(now==1-y[last])).sum()))
    for seed in map(str,SEEDS):
        def total(m,cases,part='all'):
            return sum(groups[seed+'/'+c][m][part]['risk'] for c in cases)
        for m in ('flat','speed'):
            checks[seed+'/'+m]=total(MAIN,CASES)<total(m,CASES)
        same=['own','echo']
        diff=['pair','except','partial']
        checks[seed+'/transfer']=total(MAIN,same)<total('separate',same)
        checks[seed+'/protect']=total(MAIN,diff)<total('shared',diff)
        checks[seed+'/except']=total(MAIN,['except'],'rare')-total('separate',['except'],'rare')<=.02*768
        checks[seed+'/delay']=total(MAIN,CASES,'delay')<total('flat',CASES,'delay')
        checks[seed+'/retain']=all(groups[seed+'/'+c]['separate']['revision']['changed']==0 for c in CASES)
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
