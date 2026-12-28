"""Evaluate frozen readout weights on the T1268 stream."""
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
import sys
import time
from train import ROOT,MODES,archive,features,labels,forward,save,read,digest

MAIN=MODES[:2]
CONTROLS=MODES[2:]+('abstain',)


def decode(a,roll=0):
    return [None if y==0 else (int(y)-1-roll)%4 for y in a.argmax(axis=1)]


def evaluate(fit):
    keys,batch=features(False)
    code,z,mask=batch
    predictions={}
    margins={}
    for k,entry in fit['models'].items():
        w=np.array(entry['weights'])
        logits=forward(w,batch,k)[0]
        predictions[k]=decode(logits)
        if k in MAIN:
            sorted_z=np.sort(logits,axis=1)
            margins[k]=(sorted_z[:,-1]-sorted_z[:,-2]).tolist()
            predictions[k+'Reverse']=decode(forward(w,tuple(a[:,::-1] for a in batch),k)[0])
            predictions[k+'Rotate']=decode(forward(w,(code,np.roll(z,1,axis=-1),mask),k)[0],1)
            predictions[k+'Flat']=decode(forward(w,(code,np.zeros_like(z),mask),k)[0])
    predictions['abstain']=[None]*len(keys)
    reference=archive('cycle_1268','decisions.json.gz')
    y=labels(False,keys)
    rows={}
    for i,key in enumerate(keys):
        prefix,side=key.rsplit('-',1)
        s=int(side)
        r=reference[prefix]
        gold=None if not y[i] else int(y[i]-1)
        kind='incomplete' if None in r['labels'][3*s:3*s+3] else 'conflict' if gold is None else 'complete'
        rows[key]=dict(gold=gold,kind=kind,reference=r['answers'][s],
                       pred={k:v[i] for k,v in predictions.items()},margin={k:v[i] for k,v in margins.items()})
    return rows


def score(rows):
    groups=defaultdict(lambda:defaultdict(Counter))
    errors={}
    for key,r in rows.items():
        seed,cue,j,t,side=key.split('-')
        y=r['gold']
        pred=r['pred']
        for name,a in {**pred,'reference':r['reference']}.items():
            for label in ['all',seed,'first'+cue,'task'+str(34+int(side)%2),r['kind'],'teach' if int(t)<=12 else 'revise']:
                groups[label][name].update(n=1,right=int(y==a),diff=int(a!=r['reference']),
                    answer=int(a is not None),miss=int(a is None and y is not None),
                    wrong=int(a is not None and a!=y),reverse=int(name in MAIN and a!=pred[name+'Reverse']),
                    rotate=int(name in MAIN and a!=pred[name+'Rotate']))
        for m in MAIN:
            if any(pred[m]!=a for a in (y,r['reference'],pred[m+'Rotate'],pred[m+'Reverse'])):
                errors.setdefault(key,[]).append(m)
    checks={}
    for m in MAIN:
        for seed in ('282000','283000'):
            g=groups[seed]
            v=g[m]
            checks[m+'-'+seed]=v['n']==1280==v['right'] and not (v['diff']+v['reverse']+v['rotate']) and all(
                v['right']>g[k]['right'] for k in CONTROLS+(m+'Flat',))
    out={key:{name:dict(v) for name,v in group.items()} for key,group in groups.items()}
    return dict(groups=out,checks=checks,errors=errors,keep=all(checks.values()))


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
    print('Checked 2560 questions',doc['checks'],{m:doc['groups']['all'][m]['right'] for m in MODES})
