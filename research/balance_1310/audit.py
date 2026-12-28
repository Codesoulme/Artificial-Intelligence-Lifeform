"""Verify feedback paths via counts of no-error and one-error hypotheses."""
from pathlib import Path
from collections import Counter
from itertools import combinations
import sys
import numpy as np
from train import ROOT,read,fit_model,prior
from calibration_1306.audit import lookup,codes
from retraction_1308.audit import tables


def check_weights(t,kernels,record):
    tab=dict(zip(t['codes'],t['values']))
    assert sorted(t['visible'])==list(range(14)) and sorted(t['questions'])==sorted(codes(14,2))
    assert len(tab)==364 and all(tab[x] in (0,1) for x in t['questions'])
    assert t['values'].count(-1)==t['values'].count(-2)==45
    offset=0
    for k,kernel in zip((2,3),kernels):
        xs=codes(14,k)
        y=np.array([tab.get(x,-3) for x in xs])
        mass=np.stack([kernel[:,y==v].sum(1) for v in (0,1)],1)
        assert np.allclose(mass,record[offset:offset+len(xs)],rtol=0,atol=1e-10)
        pred=[0 if .9<=a<=1.1 and b<=.1 else 1 if .9<=b<=1.1 and a<=.1 else -4 for a,b in mass]
        assert pred==np.where(y<0,-4,y).tolist()
        offset+=len(xs)
    assert len(record)==offset


def select(masks,fresh,used,omit,r):
    n=fresh.bit_count()
    size=n+used.bit_count()
    best=None
    addr=None
    for i,b in enumerate(masks):
        if i in omit:
            continue
        a=(b&fresh).bit_count()
        c=(b&used).bit_count()
        left=a+c
        if left in (0,size):
            continue
        if r:
            # In the yes branch a correct fresh explanation leaves r continuations.
            yes=a*r+n-a+c
            no=(n-a)*r+a+used.bit_count()-c
            loss=(abs(yes-no),abs(size-2*left))
        else:
            loss=(0,abs(size-2*left))
        if best is None or loss<best:
            addr,best=i,loss
    return addr


def replay(masks,test,true,f,m,record,ref,cache):
    fresh=(1<<92)-1
    used=actual=cost=0
    omit=frozenset()
    drops=[]
    log=[]
    for turn in range(1,13):
        if (fresh|used).bit_count()<2:
            break
        r=13-turn if m in ('weighted','exact') else 0
        key=fresh,used,omit,r
        if key not in cache:
            cache[key]=select(masks,*key)
        addr=cache[key]
        if addr is None:
            break
        flip=turn in ((1,2) if f==13 else (f,))
        actual+=int(flip)
        cost+=1 if addr<91 else 2
        if m=='unique':
            omit=omit|{addr}
        yes=masks[addr]
        y=int(bool(yes&(1<<true))!=flip)
        agree=yes if y else ~yes
        fresh,used=fresh&agree,(fresh&~agree)|(used&agree)
        if not (fresh|used)&(1<<true):
            drops.append(turn)
        log.append([addr,y,[i for i in range(92) if (fresh|used)&(1<<i)]])
    assert log==record['log']
    live=log[-1][-1] if log else list(range(92))
    if live:
        v=test[live]
        now=np.where((v.min(0)==v.max(0))&(v.min(0)>=0),v.min(0),-4)
    else:
        now=np.full(364,-4)
    assert now.tolist()==record['now']
    y=test[true]
    return dict(valid=int((y>=0).sum()),correct=int((y==now).sum()),wrong=int(((now>=0)&(now!=y)).sum()),
                defer=int((now<0).sum()),diff=int((now!=ref).sum()),actual=actual,asks=len(log),
                repeat=len(log)-len({x[0] for x in log}),cost=cost,drops=drops)


def audit(root):
    fit=read(root/'fit.json')
    rows=read(root/'decisions.json.gz')
    doc=read(root/'score.json')
    assert len(fit)==32 and len(rows)==2 and fit[:16]==prior('fit.json')['14']
    methods=['plain','unique','weighted','exact']
    groups={}
    checks={}
    for seed in ('282000','283000'):
        data=read(root/(seed+'.json.gz'))
        old=read(ROOT.parent/'filtering_1309/results'/(seed+'.json.gz'))['rows']
        assert len(data['rows'])==len(rows[seed])==896
        kernels=lookup(14,fit_model(int(seed))[0]['relative'])
        agg={}
        for j,t in enumerate(fit):
            check_weights(t,kernels,data['masses'][j])
            bank,test,swap=tables(t)
            test=np.array(test)
            cache={}
            for k,idx in [('clean',0),('swap',swap)]:
                for f in range(14):
                    label=f'{j}/{k}/{f}'
                    key=seed+('/old/' if j<16 else '/new/')+k+'/'+str(f)
                    seq=data['rows'][label]
                    if j<16:
                        assert seq['plain']==old[label]['rnn']
                    assert set(seq)==set(methods)
                    for m in methods:
                        obs=replay(bank,test,idx,f,m,seq[m],seq['exact']['now'],cache)
                        assert rows[seed][label][m]==obs
                        obs['lost']=int(bool(obs.pop('drops')))
                        agg.setdefault(key,{}).setdefault(m,Counter()).update(obs)
        for key,counts in agg.items():
            groups[key]={m:dict(v) for m,v in counts.items()}
            a=counts['weighted']
            if not key.endswith('/13'):
                checks[key]=a['wrong']+a['lost']+a['diff']==0 and 100*a['correct']>=90*a['valid']
            if key.endswith('/0'):
                checks[key+'/repeat']=a['repeat']<counts['plain']['repeat']
                prefix=key[:-2]
                worst={m:min(agg[prefix+'/'+str(i)][m]['correct'] for i in range(13)) for m in methods}
                checks[prefix+'/gain']=worst['weighted']>=max(worst['unique'],1+worst['plain'])
    assert doc==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified future branch sizes, archive evidence and every retained explanation.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
