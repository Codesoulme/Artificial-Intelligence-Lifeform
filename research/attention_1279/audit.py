"""Rebuild sentences and predictions independently, and check analytic gradients."""
from pathlib import Path
import sys
import math
import numpy as np
from train import ROOT,read,objective


def inventory(d):
    banks=[]
    for y in range(3):
        times=('上次 上回 最近一次' if y==0 else '此刻 现在 当前').split()
        actions=('估计 推断 推测' if y==1 else '确认 查实 核实').split()
        banks.append([t+a+'的'+n for i,t in enumerate(times) for j,a in enumerate(actions)
                      for k,n in enumerate(('去向','方向','方位')) if (i+j+k)%3==d])
    return banks


def make(banks,extra):
    rows=[]
    verb='讲' if extra else '提供'
    for i in range(3):
        for j in range(i+1,3):
            for k,x in enumerate(banks[i]):
                for y in ([banks[j][(k+1)%9]] if extra else banks[j]):
                    for n,r,p,q in [(i,j,x,y),(j,i,y,x)]:
                        a='请'+verb+p
                        b='勿'+verb+q
                        rows.append(dict(text=f'{a}，{b}。',normal=n,reverse=r))
                        rows.append(dict(text=f'{b}，{a}。',normal=n,reverse=r))
    return rows


def check_gradient():
    rng=np.random.default_rng(1279)
    x=rng.normal(size=(7,2,6))
    m=np.array([[0,1],[1,0],[1,2],[2,1],[0,2],[2,0],[1,2]])
    y=np.arange(7)%3
    for method in ('gate','order','mean','hard'):
        w=rng.normal(size=(22 if method=='order' else 6,3))*.2
        g=rng.normal(size=5) if method=='gate' else np.zeros(5)
        _,dw,dg=objective(x,m,y,w,g,method)
        for k in range(4):
            a=rng.normal(size=w.shape)
            b=rng.normal(size=g.shape) if method=='gate' else np.zeros(5)
            loss=lambda h:objective(x,m,y,w+h*a,g+h*b,method)[0]
            assert abs((loss(1e-5)-loss(-1e-5))/2e-5-(a*dw).sum()-(b*dg).sum())<1e-7


def logits(s,h,method,alphabet):
    u,v=s[:-1].split('，')
    vec=lambda p:[p[1:].count(c) for c in alphabet]+[1]
    a,b=vec(u),vec(v)
    if method=='order':
        mark=lambda p:[int(c==p[0]) for c in alphabet]
        z=a+mark(u)+b+mark(v)
    else:
        if method=='hard':
            p=float(alphabet[h['marker']]==u[0])
        elif method=='mean':
            p=0.5
        else:
            p=1/(1+math.exp(h['g'][alphabet.index(v[0])]-h['g'][alphabet.index(u[0])]))
        z=[p*x+(1-p)*y for x,y in zip(a,b)]
    return [math.fsum(t*c for t,c in zip(z,w,strict=True)) for w in zip(*h['w'])]


def audit(root):
    check_gradient()
    fit=read(root/'fit.json')
    scores=read(root/'score.json')
    result=read(root/'decisions.json.gz')
    parent=ROOT.parent/'mandarin_1278'
    base=read(parent/'support.json.gz')['items']
    old=read(parent/'transfer.json.gz')
    extra=make(inventory(1),True)
    assert len(extra)==108
    seen={s.lstrip('请勿报讲说提供') for r in base+old+extra for s in r['text'][:-1].split('，')}
    bank=[[p for p in group if p not in seen] for group in inventory(2)]
    assert min(map(len,bank))>=6
    fresh=make(bank,False)
    assert result['data']==dict(old=[{k:r[k] for k in ('text','normal','reverse')} for r in old],fresh=fresh)
    checks={}
    names=set()
    for level,teach in [('base',base),('extended',base+extra)]:
        ok=True
        for task in ('normal','reverse'):
            f=fit[level+'/'+task]
            alpha=f['alphabet']
            assert alpha==sorted({c for r in teach for c in r['text'] if c not in '，。'})
            assert set(f['models'])=={'gate','order','mean','hard'}
            for method,h in f['models'].items():
                ls=[]
                for r in teach:
                    z=logits(r['text'],h,method,alpha)
                    ls.append(math.log(sum(math.exp(t) for t in z))-z[r[task]])
                assert abs(sum(ls)/len(ls)-h['loss'][-1])<1e-10
                if method=='hard':
                    assert h['loss'][-1]==min(f['hardLoss'])
            for part,rows in [('old',old),('fresh',fresh)]:
                name='/'.join((level,task,part))
                names.add(name)
                pred=result['predictions'][name]
                assert set(pred)==set(f['models'])
                for method,h in f['models'].items():
                    v=pred[method]
                    assert len(v)==len(rows)
                    for r,y in zip(rows,v):
                        z=logits(r['text'],h,method,alpha)
                        assert 0<=y<3 and max(z)-z[y]<1e-11
                    w=[i for i,r in enumerate(rows) if v[i]!=r[task]]
                    allright=sum(all(v[k]==rows[k][task] for k in range(i,i+4)) for i in range(0,len(v),4))
                    assert scores['groups'][name][method]==dict(n=len(v),wrong=w,errors=len(w),
                        forced=sum(r[task]==2 and y<2 for y,r in zip(v,rows)),
                        refused=sum(r[task]<2 and y==2 for y,r in zip(v,rows)),
                        quartets=allright,flips=sum(a!=b for a,b in zip(v[::2],v[1::2])))
                    if method=='gate' and allright!=len(v)//4:
                        ok=False
                    if part=='fresh' and method in ('order','mean') and not w:
                        ok=False
        checks[level]=ok
    assert set(scores['groups'])==names==set(result['predictions'])
    assert scores['checks']==checks and scores['keep']==checks['extended']
    print('Verified directions, teaching loss, disjoint content, predictions and pass criteria.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
