"""Unroll prefixes without the tree and replay each selection with exact table masks."""
from pathlib import Path
from collections import Counter
import sys
import numpy as np
from train import ROOT,read,fit_model
from retraction_1308.audit import tables


def unroll(params,arr):
    weights,v=params
    tests=[]
    bits=[True]
    assert len(arr)==12
    for size,row in enumerate(arr,1):
        n=2**size
        values=np.arange(n)
        h=np.zeros((n,12))
        for step in range(size-1,-1,-1):
            x=(values>>step)&1
            h=np.tanh(h@weights[:12]+weights[-1]+x[:,None]*weights[12])
        z=h@v[:-1]+v[-1]
        assert len(row)==n and np.allclose(z,row,atol=1e-10,rtol=0)
        assert np.array_equal(z>=0,np.asarray(row)>=0)
        decisions=(z>=0).tolist()
        bits.extend(decisions)
        tests.append(dict(drop=[ix for ix,v0 in enumerate(decisions) if not v0 and ix.bit_count()<2],
                          extra=[ix for ix,v0 in enumerate(decisions) if v0 and ix.bit_count()>=2]))
    return bits,tests


def replay(bank,test,truth,f,m,leaves,seen,record):
    alive=(1<<92)-1
    paths=[1]*92
    log=[]
    drops=[]
    actual=0
    for turn in range(1,13):
        if m=='silent' or alive.bit_count()<2:
            break
        if alive not in seen:
            best=0
            ask=None
            for i,mask in enumerate(bank):
                prod=(alive&mask).bit_count()*(alive&~mask).bit_count()
                if prod>best:
                    best,ask=prod,i
            seen[alive]=ask
        ask=seen[alive]
        if ask is None:
            break
        flip=turn in ((1,2) if f==13 else (f,))
        actual+=int(flip)
        mask=bank[ask]
        y=int(bool(mask&(1<<truth))!=flip)
        keep=[]
        for i in range(92):
            paths[i]=paths[i]*2+int((mask>>i)&1!=y)
            take=leaves[paths[i]-1] if m=='rnn' else paths[i].bit_count()<=1+int(m=='one')
            if take:
                keep.append(i)
        log.append([ask,y,keep])
        alive=sum(1<<ix for ix in keep)
        if truth not in keep:
            drops.append(turn)
    assert log==record['log']
    now=[]
    for i in range(364):
        votes={test[h][i] for h in range(92) if alive&(1<<h)}
        now.append(min(votes) if votes=={0} or votes=={1} else -4)
    assert now==record['now']
    gold=test[truth]
    hit=sum(a==b for a,b in zip(now,gold))
    abstain=sum(a==-4 for a in now)
    return dict(valid=sum(a in (0,1) for a in gold),correct=hit,wrong=364-hit-abstain,defer=abstain,
                asks=len(log),actual=actual,drops=drops)


def audit(root):
    fit=read(root/'fit.json')
    rows=read(root/'decisions.json.gz')
    doc=read(root/'score.json')
    assert len(fit)==16 and len(rows)==2
    methods=['one','rnn','trust','silent']
    groups={}
    checks={}
    for seed in ('282000','283000'):
        data=read(root/(seed+'.json.gz'))
        params,trace=fit_model(int(seed))
        assert trace==data['trace'] and len(data['rows'])==len(rows[seed]['out'])==448
        leaves,tests=unroll(params,data['logits'])
        assert tests==rows[seed]['tests']
        checks[seed+'/rule']=sum(len(x['drop'])+len(x['extra']) for x in tests)==0
        agg={}
        for j,t in enumerate(fit):
            bank,test,swap=tables(t)
            seen={}
            for k,idx in [('clean',0),('swap',swap)]:
                for f in range(14):
                    label=f'{j}/{k}/{f}'
                    key=f'{seed}/{k}/{f}'
                    seq=data['rows'][label]
                    assert set(seq)==set(methods)
                    for m in methods:
                        obs=replay(bank,test,idx,f,m,leaves,seen,seq[m])
                        obs['diff']=sum(u!=v for u,v in zip(seq[m]['now'],seq['one']['now']))
                        assert rows[seed]['out'][label][m]==obs
                        obs['lost']=int(bool(obs.pop('drops')))
                        agg.setdefault(key,{}).setdefault(m,Counter()).update(obs)
        for key,counts in agg.items():
            groups[key]={m:dict(v) for m,v in counts.items()}
            if not key.endswith('/13'):
                a=counts['rnn']
                checks[key+'/match']=a['wrong']+a['lost']+a['diff']==0
                checks[key+'/cover']=min(a['correct'],counts['one']['correct'])*100>=a['valid']*90
    assert doc==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified every prefix decision, intervention and final vote.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
