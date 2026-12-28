"""Recover, append, withdraw and quantify changes on unedited objects."""
from pathlib import Path
import copy
import sys
import time
import json
from train import (read,save,digest,ROOT,SEEDS,MAIN,NAMES,decide,EditableMemory,
                   histories,readings,change,np)


def evaluate(fit,root=ROOT/'results'):
    rows={}
    for seed in map(str,SEEDS):
        data=read(root/(seed+'.json.gz'))['records']
        for name,books,good,extra in histories(fit):
            item=data[name]
            snap=item['snapshot']
            broken=copy.deepcopy(snap)
            broken['body']['version']+=1
            try:
                EditableMemory.restore(broken)
            except ValueError:
                pass
            else:
                raise AssertionError('modified snapshot accepted')
            model=EditableMemory.restore(snap)
            assert model.snapshot()==snap
            assert np.array_equal(readings(model),item['steps'][-1])
            n=len(books['a'])
            assert model.append('a',extra)==n
            added=readings(model)
            work=change(model,0)
            erased=readings(model)
            assert model.slots['a'][0] is None
            steps=np.concatenate((item['steps'],np.stack([added,erased])))
            rows[seed+'/'+name]=dict(p=steps.tolist(),actions=decide(steps).tolist(),
                work=item['work']+[work],matrix=item['matrix'],storage=item['storage'])
    return rows


def summary(items):
    p=np.array([z['p'] for z in items])
    y=np.array([z['actions'] for z in items])
    out=dict(cases=len(items),matrix=max(z['matrix'] for z in items),storage=max(z['storage'] for z in items),
             work=np.max([z['work'] for z in items],axis=0).tolist())
    for label,i,j in [('append',1,2),('correction',0,2),('middle',2,3),('last',3,4),('first',5,6)]:
        delta=abs(p[:,i]-p[:,j])
        flip=y[:,i]!=y[:,j]
        def count(d,v):
            return dict(prob=int((d>1e-10).sum()),action=int(v.sum()),maximum=round(float(d.max()),10))
        out[label]=dict(target=count(delta[:,0,1],flip[:,0,1]),other=count(delta[:,1:,1],flip[:,1:,1]),
                        isolated=count(delta[:,1:,2],flip[:,1:,2]))
    return out


def score(rows,fit):
    groups={}
    checks={}
    for seed in map(str,SEEDS):
        for n in fit['lengths']:
            key=f'{seed}/{n}'
            items=[r for k,r in rows.items() if k.startswith(key+'/')]
            g=groups[key]=summary(items)
            checks[key+'/work']=g['work']==[int(np.log2(n))]*3+[int(np.log2(n))+1]
            checks[key+'/isolation']=all(not g[k]['isolated']['prob'] for k in ('correction','middle','last','first'))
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
