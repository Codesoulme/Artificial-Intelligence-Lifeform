"""Frozen intervention study on the T1269 failure."""
from pathlib import Path
from fractions import Fraction as Q
from collections import Counter
from itertools import product
import time
import sys
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from reader_1269.train import features,forward,read,digest,save,archive
from ties_1260.readout import predict

NAMES=('joint1','joint2')
BRANCHES=('plain','gate','value','both')


def exact(w):
    a,b,c,d,e=map(Q,w[18:])
    def best(counts):
        return max(a+b*x+c*x*x+d*sum(counts)+e*sum(y*y for y in counts) for x in counts)
    u=best([0,1,1,1])
    v=best([0,0,1,2])
    return dict(unique=str(u),conflict=str(v),difference=str(v-u),
                higher=v>u,negativeLocal=(b<0 and c<0),positiveSquares=e>0)


def analyze():
    fit=archive('reader_1269','fit.json')
    reference=archive('reader_1269','decisions.json.gz')
    params=archive('ties_1260','weights.json')
    rows={}
    for split,training in [('train',True),('test',False)]:
        keys,batch=features(training)
        code,_,mask=batch
        doc=archive('response_1267' if training else 'cycle_1268','decisions.json.gz')
        for k in keys:
            prefix,index=k.rsplit('-',1)
            j=int(index)
            r=doc[prefix]
            gold=r['gold'][j]
            kind='complete' if gold is not None else 'incomplete' if None in r['labels'][3*j:3*j+3] else 'conflict'
            rows[split+'-'+k]=dict(gold=gold,kind=kind)
        for name in NAMES:
            w=np.asarray(fit['models'][name]['weights'])
            original,(_,_,weight,p,_)=forward(w,batch,name)
            hard=(weight>.5).astype(float)
            mismatch=(hard!=(np.isin(code,[3,13])*mask)).sum(axis=1)
            hardp=np.eye(4)[p.argmax(axis=2)]
            a,b,c,d,e=w[18:]
            for mode in BRANCHES:
                selected=hard if mode in ('gate','both') else weight
                values=hardp if mode in ('value','both') else p
                x=np.einsum('ij,ijk->ik',selected,values)
                z=a+b*x+c*x*x+(d*x+e*x*x).sum(axis=1,keepdims=True)
                if mode=='plain':
                    assert np.array_equal(z,original[:,1:])
                for i,k in enumerate(keys):
                    obj=rows[split+'-'+k].setdefault(name,{})
                    pick=int(z[i].argmax())
                    high=float(z[i,pick])
                    obj[mode]=dict(first=pick,high=high,pred=pick if high>0 else None)
                    if mode=='both':
                        counts=x[i].astype(int).tolist()
                        obj.update(counts=counts,mismatch=int(mismatch[i]),tail=None if sum(counts)>3 else predict(counts,params)['answer'])
                    if mode=='plain' and not training:
                        assert obj[mode]['pred']==reference[k]['pred'][name]
    assert len(rows)==3712
    return rows


def summarize(inputs,name):
    modes={}
    for mode in BRANCHES+('tail',):
        v=Counter()
        limits={'complete':[],'conflict':[],'incomplete':[]}
        for key,r in inputs.items():
            gold=r['gold']
            kind=r['kind']
            source=r[name]
            original=source['plain']['pred']
            branch=source[mode]
            a=branch if mode=='tail' else branch['pred']
            v.update(n=1,right=int(a==gold),fixed=int(original!=gold==a),lost=int(original==gold!=a))
            v[kind]+=1
            if a!=gold:
                v['miss' if a is None else kind+'Wrong']+=1
            if mode!='tail':
                limits[kind].append((branch['high'],key))
                v['forcedWrong']+=int(gold is not None and branch['first']!=gold)
        if mode!='tail':
            low=min(limits['complete'])
            conflict=max(limits['conflict'])
            incomplete=max(limits['incomplete'])
            v=dict(v)
            v.update(minComplete=list(low),maxConflict=list(conflict),maxIncomplete=list(incomplete),
                     separates=low[0]>conflict[0],allSeparate=low[0]>max(conflict[0],incomplete[0]))
        modes[mode]=dict(v)
    freq=Counter(str(sum(r[name]['counts'])) for r in inputs.values())
    mismatches=sum(r[name]['mismatch'] for r in inputs.values())
    large=sum(sum(r[name]['counts'])>3 for r in inputs.values())
    both=modes['both']
    located=not both['forcedWrong'] and not both['separates'] and modes['tail']['right']==len(inputs)
    return dict(modes=modes,mismatch=mismatches,tooMany=large,selected=dict(freq),located=located)


def score(rows):
    fit=archive('reader_1269','fit.json')
    result={}
    for name in NAMES:
        f=fit['models'][name]
        section=result[name]=dict(exact=exact(f['weights']))
        for split in ('train','test'):
            batch={k:v for k,v in rows.items() if k.startswith(split+'-')}
            section[split]=summarize(batch,name)
        assert section['train']['modes']['plain']['right']==f['curve']['320']['right']
    return result


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    start=time.perf_counter_ns()
    rows=analyze()
    doc=score(rows)
    duration=time.perf_counter_ns()-start
    if len(sys.argv)==1:
        root=ROOT/'results'
        assert rows==read(root/'decisions.json.gz') and doc==read(root/'score.json')
        assert all(digest(root/k)==v for k,v in read(root/'records.json').items())
    else:
        root=Path(sys.argv[1])
        save(root,'score.json',doc)
        save(root,'decisions.json.gz',rows)
        save(root,'timing.json',dict(ns=duration))
    print('Checked frozen decisions and threshold feasibility',[(m,doc[m]['test']['located']) for m in NAMES])
