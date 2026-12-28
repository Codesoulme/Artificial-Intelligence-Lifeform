"""Replay selected feedback and compare frozen and counterfactual schedules."""
from pathlib import Path
import sys
import time
from train import (ROOT,read,save,digest,SEEDS,fingerprint,np,MAIN,ARMS,pretrained,
                   world,Reviewer,play,flush)


def evaluate(cfg,root=ROOT/'results'):
    rows={}
    for seed in map(str,SEEDS):
        raw=read(root/(seed+'.json.gz'))
        params=pretrained(seed)
        assert raw['params']==fingerprint(params)
        for k,u in zip(cfg['widths'],cfg['seeds']):
            stream=world(u,k)
            methods={}
            for m in ARMS:
                rec=raw['records'][str(k)][m]
                assert fingerprint(rec['state'])==rec['checksum']
                resumed=Reviewer(params,k,m,rec['state'])
                schedule=methods.get(MAIN,{}).get('rows')
                series=rec['prefix']+play(resumed,stream,64,schedule)
                final=flush(resumed,stream)
                original=Reviewer(params,k,m)
                assert series==play(original,stream,64,schedule)
                assert final==flush(original,stream)
                methods[m]=dict(rows=series,received=final['received'],final=fingerprint(final))
            rows[f'{seed}/{k}']=methods
    return rows


def score(rows,fit):
    groups={}
    checks={}
    for key,methods in rows.items():
        seed,width=key.split('/')
        k=int(width)
        stream=world(fit['seeds'][fit['widths'].index(k)],k)
        old=np.stack([x[:,0] for _,x,_,_ in stream])
        y=np.stack([truth for _,_,truth,_ in stream])
        echo=np.stack([f for _,_,_,f in stream])
        g=groups[key]={}
        for m,rec in methods.items():
            z=rec['rows']
            assert len(z)==64
            if m.endswith('_locked'):
                assert all(v['idx']==w['idx'] for v,w in zip(z,methods[MAIN]['rows']))
            expected=128 if m in ('complete','all_locked') else 0 if m in ('empty','none_locked') else 32
            assert rec['received']==64*expected
            a=old.copy()
            selected=np.zeros_like(a)
            for i,d in enumerate(z):
                assert len(set(d['idx']))==len(d['idx'])==32
                a[i,d['idx']]=np.array(d['values'])[:,0]
                selected[i,d['idx']]=1
            prob=np.array([d['forecasts'] for d in z],dtype=np.int64)
            for name,span in [('early',slice(32)),('late',slice(32,64)),('all',slice(64))]:
                truth=y[span]
                before=old[span]==truth
                right=a[span]==truth
                skip=a[span]<0
                wrong=~skip&~right
                repair=int((~before&right).sum())
                damage=int((before&wrong).sum())
                freq=selected[span].sum(0)
                diff=prob[span]-10000000*echo[span]
                g.setdefault(name,{})[m]=dict(repair=repair,damage=damage,net=repair-damage,
                   withdraw=int((~before&skip).sum()),lost=int((before&skip).sum()),
                   cost=int(4*wrong.sum()+skip.sum()),baseline=int(4*(~before).sum()),
                   never=int((freq==0).sum()),least=int(freq.min()),most=int(freq.max()),
                   squared=int((diff*diff).sum()))
        a,b=g['late'],g['all']
        checks[key+'/prediction']=a[MAIN]['squared']<min(a[m]['squared'] for m in ('empty','shift_locked'))
        checks[key+'/net']=a[MAIN]['net']>0
        checks[key+'/cost']=a[MAIN]['cost']<a['none_locked']['cost']
        checks[key+'/gap']=100*a[MAIN]['cost']<=105*a['all_locked']['cost']
        checks[key+'/benefit']=b[MAIN]['cost']<min(b[MAIN]['baseline'],b['rotate']['cost'])
        checks[key+'/coverage']=b[MAIN]['never']==0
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
