"""Frozen regression. Predict before consulting the original reference or labels."""
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import sys
import time
from train import ROOT,MAIN,MODES,archive,features,labels,evidence,read,digest,save

CONTROLS=('count','square','random','flat','abstain','joint')


def predict(batch,w,m,fits,variant='full',offset=0):
    x,top,joint=evidence(batch,w,m.startswith('hard'))
    out={}
    for key in MODES if variant=='full' else (variant,):
        z=x@fits[key if key in MODES else 'full']['coef']
        out[key]=[int((p-offset)%4) if a>0 else None for p,a in zip(top,z,strict=True)]
        if key=='full':
            out['joint']=[None if j<0 else int(j) for j in joint]
            out['abstain']=[None]*len(z)
            out['logit']=z.tolist()
    return out


def evaluate(fit):
    keys,batch=features(False)
    code,value,mask=batch
    frozen=archive('reader_1269','fit.json')['models']
    preds={}
    for m in MAIN:
        w=np.array(frozen['joint'+m[-1]]['weights'])
        r=preds[m]=predict(batch,w,m,fit[m])
        r.update(predict(tuple(a[:,::-1] for a in batch),w,m,fit[m],'reverse'))
        r.update(predict((code,np.roll(value,1,axis=-1),mask),w,m,fit[m],'rotate',1))
        r.update(predict((code,np.zeros_like(value),mask),w,m,fit[m],'flat'))
    reference=archive('cycle_1268','decisions.json.gz')
    old=archive('reader_1269','decisions.json.gz')
    y=labels(False,keys)
    rows={}
    for i,key in enumerate(keys):
        prefix,side=key.rsplit('-',1)
        s=int(side)
        r=reference[prefix]
        gold=None if not y[i] else int(y[i]-1)
        kind='incomplete' if None in r['labels'][3*s:3*s+3] else 'conflict' if gold is None else 'complete'
        row=rows[key]=dict(gold=gold,kind=kind,reference=r['answers'][s])
        for m,data in preds.items():
            row[m]={k:v[i] for k,v in data.items()}
            assert row[m]['joint']==old[key]['pred']['joint'+m[-1]]
    return rows


def score(rows):
    groups=defaultdict(lambda:defaultdict(lambda:defaultdict(Counter)))
    checks={}
    errors=defaultdict(list)
    for key,r in rows.items():
        y=r['gold']
        for m in MAIN:
            a=r[m]
            if len({y,a['full'],a['rotate'],a['reverse'],r['reference']})>1:
                errors[m].append(key)
            for label in ['all',key.split('-')[0],r['kind']]:
                for k in ('full','reverse','rotate','reference')+CONTROLS:
                    p=r[k] if k=='reference' else a[k]
                    groups[m][label][k].update(n=1,right=int(p==y),miss=int(p is None and y is not None),
                        wrong=int(p is not None and p!=y),fixed=int(a['joint']!=y==p),
                        lost=int(a['joint']==y!=p),changed=int(p!=a['full']))
    for m in MAIN:
        for seed in ('282000','283000'):
            v=groups[m][seed]
            checks[m+'-'+seed]=(v['full']['right']==v['full']['n']==1280 and
                all(v[k]['changed']==0 for k in ('reverse','rotate','reference')) and
                all(v[k]['right']<1280 for k in CONTROLS))
    keep={branch:all(v for k,v in checks.items() if k.startswith(branch)) for branch in ('soft','hard')}
    return dict(groups=groups,errors=errors,checks=checks,keep=keep)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    start=time.perf_counter_ns()
    model=read((Path(sys.argv[2]) if len(sys.argv)>1 else ROOT/'results')/'fit.json')
    rows=evaluate(model)
    doc=score(rows)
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
    print('Checked 2560 questions',doc['checks'],doc['keep'])
