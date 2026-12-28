"""Compare decisions by conditional and realized costs on the same prefixes."""
from pathlib import Path
import time
import sys
from train import read,save,digest,ROOT,SEEDS,MAIN,NAMES,CASES,np,decide,material,targets,Memory


def resume(item,order,a,b):
    import copy
    state=item['snapshot']
    broken=copy.deepcopy(state)
    broken['body']['items'][0][1][0][0]+=1
    try:
        Memory.restore(broken)
    except ValueError:
        pass
    else:
        raise AssertionError('accepted damaged snapshot')
    memory=Memory.restore(state)
    assert memory.snapshot()==state and len(memory.bank)==8
    diff=0.
    assert len(item['suffix'])==58
    for j,(k,i) in enumerate(order[58:]):
        p=memory.write(str(k),a[i,k,0],b[i,k,0])[:,0]
        diff=max(diff,float(np.max(abs(p-item['suffix'][j]))))
        assert decide(p).tolist()==[item['acts'][m][58+j][0] for m in NAMES]
    assert diff<1e-12
    return len(item['suffix'])


def evaluate(fit,root=ROOT/'results'):
    rows={}
    for seed in map(str,SEEDS):
        data=read(root/(seed+'.json.gz'))['records']
        for case,order,a,b,y in material(fit):
            _,ref=targets(a,b,y,order,CASES[case])
            acts=dict(data[case]['acts'],exact=decide(ref).tolist())
            rows[seed+'/'+case]=dict(acts=acts,resumed=resume(data[case],order,a,b))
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
    for case,order,a,b,gold in material(fit):
        y,p=targets(a,b,gold,order,CASES[case])
        key,step=map(np.array,zip(*order))
        masks=dict(all=step>=0,rare=key==7,early=step<4,late=step>=4)
        for seed in map(str,SEEDS):
            name=seed+'/'+case
            g=groups[name]={}
            for m,act in rows[name]['acts'].items():
                v=np.array(act)
                g[m]={k:measure(y[q],v[q],p[q]) for k,q in masks.items()}
    for seed in map(str,SEEDS):
        def total(m,cases,part='all'):
            return sum(groups[seed+'/'+c][m][part]['risk'] for c in cases)
        pair=['alternating','half']
        checks[seed+'/binary']=total(MAIN,pair)<total('binary',pair)
        checks[seed+'/shared']=total(MAIN,pair)<total('shared',pair)
        checks[seed+'/all']=total(MAIN,CASES)<total('separate',CASES)
        for c in ('own','echo'):
            checks[seed+'/'+c]=total(MAIN,[c])-total('binary',[c])<=.01*7424
        checks[seed+'/exception']=total(MAIN,['exception'],'rare')-total('separate',['exception'],'rare')<=.02*256
        checks[seed+'/resume']=all(rows[seed+'/'+c]['resumed']==58 for c in CASES)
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
