"""Evaluate calibration outside the selected set as well as action costs."""
from pathlib import Path
import sys
import time
from train import (ROOT,read,save,digest,SEEDS,fingerprint,np,MAIN,ARMS,pretrained,
                   world,Reviewer,play,finish,calibrate,CASES,rounded)


def evaluate(cfg,root=ROOT/'results'):
    rows={}
    for seed in map(str,SEEDS):
        raw=read(root/(seed+'.json.gz'))
        params=pretrained(seed)
        cal=calibrate(int(seed))
        assert raw['params']==fingerprint(params) and cal==raw['cal']
        for k,u in zip(cfg['widths'],cfg['seeds']):
            for case in CASES:
                stream=world(u,k,case)
                methods={}
                for m in ARMS:
                    rec=raw['records'][str(k)][m]
                    assert fingerprint(rec['state'])==rec['checksum']
                    resumed=Reviewer(params,k,m,cal,rec['state'])
                    schedule=methods.get(MAIN,{}).get('rows')
                    series=rec['prefix']+play(resumed,stream,64,schedule)
                    final=finish(resumed,stream)
                    original=Reviewer(params,k,m,cal)
                    assert series==play(original,stream,64,schedule)
                    assert final==finish(original,stream)
                    methods[m]=dict(rows=series,received=final['received'],final=fingerprint(final))
                rows[f'{seed}/{k}/{case}']=methods
    return rows


def score(rows,fit):
    groups={}
    checks={}
    for key,methods in rows.items():
        seed,width,case=key.split('/')
        k=int(width)
        stream=world(fit['seeds'][fit['widths'].index(k)],k,case)
        old=np.stack([x[:,0] for _,x,_,_,_ in stream])
        y=np.stack([truth for _,_,truth,_,_ in stream])
        actual=rounded(np.stack([p[:,1] for p,_,_,_,_ in stream]))
        g=groups[key]={}
        for m,rec in methods.items():
            z=rec['rows']
            assert len(z)==64 and rec['received']==2048
            if m=='locked':
                assert all(v['idx']==w['idx'] for v,w in zip(z,methods[MAIN]['rows']))
            a=old.copy()
            for i,d in enumerate(z):
                assert len(set(d['idx']))==len(d['idx'])==32
                a[i,d['idx']]=np.array(d['values'])[:,0]
            estimates=np.array([d['estimate'] for d in z],dtype=np.int64)
            for name,span in [('early',slice(32)),('late',slice(32,64)),('onset',slice(32,40)),('end',slice(48,64))]:
                truth=y[span]
                before=old[span]==truth
                right=a[span]==truth
                skip=a[span]<0
                wrong=~skip&~right
                repair=int((~before&right).sum())
                damage=int((before&wrong).sum())
                diff=estimates[span]-actual[span]
                g.setdefault(name,{})[m]=dict(repair=repair,damage=damage,net=repair-damage,
                   withdraw=int((~before&skip).sum()),lost=int((before&skip).sum()),
                   cost=int(4*wrong.sum()+skip.sum()),baseline=int(4*(~before).sum()),
                   squared=int((diff*diff).sum()))
        late,end=g['late'],g['end']
        r=late[MAIN]
        checks[key+'/net']=r['net']>0
        checks[key+'/prior']=r['cost']<r['baseline']
        if case=='steady':
            checks[key+'/stable']=100*r['cost']<=103*late['frozen']['cost']
        else:
            for m in ('frozen','mean','locked'):
                checks[key+'/'+m]=r['cost']<late[m]['cost']
            checks[key+'/half']=2*end[MAIN]['squared']<=end['frozen']['squared']
            checks[key+'/mean_error']=end[MAIN]['squared']<end['mean']['squared']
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
