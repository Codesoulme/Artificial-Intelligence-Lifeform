"""Reconstruct individual events, peer targets, prefix ambiguity and costs."""
from pathlib import Path
from collections import Counter
from itertools import product
import sys
import numpy as np
from train import read,ROOT,courses,fit_model


def stream(row,lag):
    v,kind,i,j=row
    jumps=[[],[4],[5],[6],[4,6],[5,7]][kind]
    y=''.join(str((v+sum(q<=t for q in jumps))%2) for t in range(1-lag,13))
    def corrupt(u):
        a=list(y)
        if u:
            start=lag+2+(u-1)//2
            for p in range(start,start+2-u%2):
                a[p]=str(1-int(a[p]))
        return ''.join(a)
    return corrupt(i),corrupt(j),y


def check_training(seed):
    src=np.random.default_rng(seed)
    other=np.random.default_rng(seed)
    for rng in (src,other):
        rng.normal(0,.15,(14,12))
        rng.normal(0,.15,13)
    for _ in range(600):
        expected=courses(src)
        samples=list(zip(*(other.integers(k,size=128).tolist() for k in (2,6,13,13))))
        values=[stream(row,0) for row in samples]
        a,b,y=np.asarray([[[int(v) for v in z] for z in seq] for seq in values]).transpose(1,2,0)
        ext=np.pad(a,((2,0),(0,0)),mode='edge')
        win=np.median(np.lib.stride_tricks.sliding_window_view(ext,5,axis=0),axis=-1)
        for m,label in [('window',win),('oracle',y),('peer',b)]:
            x,target=expected[m]
            assert np.array_equal(x,a[:10]) and np.array_equal(target,label[:10])


def floor(streams,example):
    counts=Counter()
    for a,b,y in streams:
        for i in range(len(y)-10,len(y)):
            counts[i,a[:i+1],b[:i+1],y[i],0]+=1
            counts[i,a,b,y[i],1]+=1
    low=cost=full=ambiguous=0
    for (t,a,b,label,final),n in counts.items():
        if label=='0':
            other=counts[t,a,b,'1',final]
            if final:
                full+=min(n,other)
            elif other:
                low+=min(n,other)
                cost+=min(n+other,4*n,4*other)
                ambiguous+=n+other
    if full:
        l,r=[streams[example[k]] for k in ('zero','one')]
        i=example['step']-1
        assert l[:2]==r[:2] and l[2][i]=='0' and r[2][i]=='1' and i>=len(l[2])-10
    else:
        assert example is None
    return dict(binary=low,cost=cost,full=full,ambiguous=ambiguous,example=example)


def predictions(wv,seq,reading):
    w,v=wv
    h=np.zeros(12)
    z=[]
    for letter in seq:
        h=np.tanh(w[:12].T@h+(w[12] if letter=='1' else -w[12])+w[13])
        z.append(float(.5+.5*np.tanh(.5*(v[-1]+v[:-1]@h))))
    assert len(z)==len(reading) and np.allclose(z,reading,rtol=0,atol=1e-10)
    return z


def summarize(actions,gold,category):
    out={}
    for k in ['all','first','second','other']:
        ids=category>=0 if k=='all' else category==['other','first','second'].index(k)
        vals=actions[ids]
        size=len(vals)
        correct=int((vals==gold[ids]).sum())
        skip=int((vals==-1).sum())
        bad=size-correct-skip
        out[k]=dict(total=size,correct=correct,wrong=bad,defer=skip,cost=4*bad+skip)
    return out


def audit(root):
    fit=read(root/'fit.json')
    rows=read(root/'decisions.json.gz')
    doc=read(root/'score.json')
    assert fit==list(map(list,product(range(2),range(6),range(13),range(13))))
    assert len(rows)==8
    groups={}
    checks={}
    for seed in ('282000','283000'):
        data=read(root/(seed+'.json.gz'))
        check_training(int(seed))
        params,trace=fit_model(int(seed))
        assert data['trace']==trace and set(params)=={'peer','window','oracle'}
        for lag in (0,8):
            streams=[stream(r,lag) for r in fit]
            observed=set(a for a,b,y in streams)
            scores={}
            for m,w in params.items():
                rec=data['records'][str(lag)][m]
                assert set(rec)==observed
                scores[m]={s:predictions(w,s,rec[s]) for s in observed}
            prefix=f'{seed}/{lag}/'
            for mode in ('independent','shared'):
                key=prefix+mode
                seq=streams if mode=='independent' else [(a,a,y) for a,b,y in streams]
                bounds=floor(seq,rows[key]['bounds']['example'])
                assert rows[key]['bounds']==bounds
                gold=np.array([[int(v) for v in y[-10:]] for a,b,y in seq])
                kinds=np.asarray([[2 if y[i-1]!=y[i-2] else int(y[i]!=y[i-1]) for i in range(len(y)-10,len(y))] for a,b,y in seq])
                methods={}
                for m,actions in rows[key]['acts'].items():
                    expected=[]
                    for a,b,y in seq:
                        out=[]
                        for i in range(len(a)-10,len(a)):
                            if m in params:
                                val=scores[m][a][i]+scores[m][b][i]
                                p=1 if val>=1.6 else 0 if val<=.4 else -1
                            elif m=='three':
                                p=int(a[i]) if len(set(a[i-2:i+1]))==1 else -1
                            elif m=='agree':
                                p=int(a[i]) if a[i]==b[i] else -1
                            else:
                                assert m=='last'
                                p=int(a[i])
                            out.append(p)
                        expected.append(out)
                    assert actions==expected
                    methods[m]=summarize(np.array(expected),gold,kinds)
                assert len(methods)==6 and all(q['all']['cost']>=bounds['cost'] for q in methods.values())
                groups[key]=dict(methods=methods,bounds=bounds)
            independent=groups[prefix+'independent']['methods']
            main=independent['peer']['all']
            checks[prefix+'errors']=main['wrong']<=202
            checks[prefix+'coverage']=main['correct']>=18252
            checks[prefix+'cost']=all(main['cost']<z['all']['cost'] for z in
                (independent['agree'],independent['window'],groups[prefix+'shared']['methods']['peer']))
    assert doc==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified streams, supervised targets, prefix bounds, costs and current decisions.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
