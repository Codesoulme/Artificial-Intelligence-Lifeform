"""Cross-process continuation, mismatched older memories and group diagnostics."""
from pathlib import Path
import sys
import time
from train import (ROOT,read,save,digest,SEEDS,fingerprint,np,MAIN,ARMS,fit,GRID,
                  choose,reports,history,rounded,track,predict,decide,advance,PairMemory)


def evaluate(cfg,root=ROOT/'results'):
    rows={}
    for seed in map(str,SEEDS):
        raw=read(root/(seed+'.json.gz'))
        params=fit(int(seed))
        assert raw['model']==params
        z=params['z']
        mean=float(GRID@params['weights'])
        for k,u in zip(cfg['widths'],cfg['seeds']):
            saved=raw['records'][str(k)]
            p,idx=choose(params['policy'],k,u,cfg['count'])
            assert saved['checksum']==fingerprint(saved['body']) and saved['body']['idx']==idx
            x,y,_=reports(u,cfg['count'],k)
            a,b,r,flips,flag=history(u+100000,cfg['count'],k)
            yes,same,r,flips,flag=a[:,idx],b[:,idx],r[idx],flips[:,idx],flag[idx]
            vals=x[idx].copy()
            vals[flag,2]=vals[flag,1]
            eligible=rounded(p[:,0])>=7500000
            assert len(idx)==eligible.sum()//4
            args=(z,k,len(idx),params['weights'])
            base=np.array(saved['body']['prefix'])
            pred={}
            for name,prior in [(MAIN,base),('shift',np.roll(base,1,axis=0))]:
                mem=PairMemory(*args)
                mem.restore(np.arange(len(idx)),prior)
                advance(mem,yes[24:],same[24:],True)
                if name==MAIN:
                    assert np.array_equal(mem.state,advance(PairMemory(*args),yes,same).state)
                pred[name]=mem.forecast()
            for name,n,hazard in [('uniform',32,params['uniform']),('average',32,mean),
                                ('fixed',32,0.),('four',4,0.),('eight',8,0.),('oracle',32,r[:,None])]:
                state=track(z,k,yes[-n:],same[-n:],hazard)
                pred[name]=(predict(z,state),np.broadcast_to(np.asarray(hazard).reshape(-1),r.shape))
            pred['flag']=(flag.astype(float),r)
            methods={}
            for m,(v,haz) in pred.items():
                methods[m]=dict(results=decide(vals,p[idx],k,v).tolist(),
                                forecast=rounded(v).tolist(),speed=rounded(haz).tolist())
            rows[f'{seed}/{k}']=dict(n=int(eligible.sum()),prior=int(((x[:,0]!=y)&eligible).sum()),
                  y=y[idx].tolist(),obs=vals.tolist(),flag=flag.astype(int).tolist(),speed=rounded(r).tolist(),
                  changes=flips.sum(0).tolist(),recent=flips[-3:].any(0).tolist(),last=flips[-1].tolist(),
                  methods=methods)
    return rows


def score(rows,fit):
    groups={}
    checks={}
    for key,z in rows.items():
        old=np.array(z['obs'])[:,0]
        y=np.array(z['y'])
        good=old==y
        copy=np.array(z['flag'])
        speed=np.array(z['speed'])
        masks=dict(all=np.ones(len(y),bool),steady=speed==0,volatile=speed>0,recent=np.array(z['recent']),
                   repeat=np.array(z['changes'])>=2,last=np.array(z['last']))
        g=groups[key]=dict(n=z['n'],prior=z['prior'],outside=4*(z['prior']-int((~good).sum())),tests={})
        for case,mask in masks.items():
            t=g['tests'][case]=dict(n=int(mask.sum()),wrong=int((mask&~good).sum()),methods={})
            for m,rec in z['methods'].items():
                a=np.array(rec['results'])[:,0]
                delta=(np.array(rec['forecast'],dtype=np.int64)-10000000*copy)[mask]
                diff=(np.array(rec['speed'],dtype=np.int64)-speed)[mask]
                wrong=(a>=0)&(a!=y)
                repair=int((mask&~good&(a==y)).sum())
                damage=int((mask&good&wrong).sum())
                cost=4*int((mask&wrong).sum())+int((mask&(a<0)).sum())
                t['methods'][m]=dict(repair=repair,damage=damage,net=repair-damage,cost=cost,
                  lost=int((mask&good&(a<0)).sum()),withdraw=int((mask&~good&(a<0)).sum()),
                  squared=int(delta@delta),speed=int(diff@diff))
        total,stable,fast=[g['tests'][name]['methods'] for name in ('all','steady','volatile')]
        a=total[MAIN]
        for m in ('uniform','average','shift'):
            checks[key+'/'+m]=a['squared']<total[m]['squared']
        checks[key+'/speed']=a['speed']<total['average']['speed']
        checks[key+'/net']=a['net']>0
        checks[key+'/benefit']=a['cost']<4*g['tests']['all']['wrong']
        checks[key+'/cost']=100*a['cost']<=103*min(total[m]['cost'] for m in ('uniform','four','eight'))
        checks[key+'/stable']=5*stable[MAIN]['net']>=4*stable['fixed']['net']
        checks[key+'/volatile']=fast[MAIN]['cost']<fast['fixed']['cost']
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
