import numpy as np
from stream1109 import ci,N
from budget1113 import optimize,lower
ARMS=('same','conflict','distinct','other','course')

def create():
    rng=np.random.default_rng(111400)
    ids=rng.random((N,48)).argsort(1)[:,:24]
    day,night=2*ids[:,:12],2*ids[:,12:]+1
    y=np.stack([rng.permutation(np.arange(12)%4) for _ in range(N)])
    z=(y+rng.integers(1,4,size=(N,1)))%4
    def task(a,b,v):
        u=np.full((N,96),-1,'i1');row=np.arange(N)[:,None];u[row,a]=y;u[row,b]=v
        for c in range(4):assert np.all((u==c).sum(1)==6)
        return u
    return dict(same=task(day,day+1,y),conflict=task(day,day+1,z),distinct=task(day,night,z),other=task(night-1,night,z))

def check_bank(bank):
    q=bank['q'];assert len(np.unique(q,axis=0))==96
    shift=np.flatnonzero((q[::2]!=q[1::2]).any(0));assert len(shift)==1
    assert len(np.unique(q[::2,shift[0]]))==len(np.unique(q[1::2,shift[0]]))==1
    x=bank['x'];intra=np.linalg.norm(x[::2]-x[1::2],axis=1)
    inter=np.linalg.norm(x[::2,None,:]-x[None,1::2,:],axis=2)[~np.eye(48,dtype=bool)]
    return dict(shift=int(shift[0]),intra=np.quantile(intra,[0,.5,1]).tolist(),inter=np.quantile(inter,[0,.5,1]).tolist())

def two_rows(bank,y):
    # Opposite constraints for the same two classes, using equal nonnegative weights.
    i,j=np.where((y[:,::2]>=0)&(y[:,1::2]>=0)&(y[:,::2]!=y[:,1::2]))
    a=2*j;b=a+1;diff=np.eye(4)[y[i,a]]-np.eye(4)[y[i,b]]
    rhs=-((bank['b'][a]-bank['b'][b])*diff).sum(1)
    norm=np.linalg.norm(bank['x'][a]-bank['x'][b],axis=1)*np.linalg.norm(diff@bank['r'].T,axis=1)
    assert np.all(norm>0)
    out=np.zeros((N,2))
    for t,m in enumerate((0.,.05)):np.maximum.at(out[:,t],i,(rhs+2*m)/norm)
    return out.T

def evaluate(bank,d,scale,tick):
    a=dict(bank,b=scale*bank['b']);out={}
    for k in ARMS:
        tick();y=d[k];w,f,g,e=optimize(a,y,tick);pred=(a['b']+a['x']@w@a['r']).argmax(-1)
        correct=(pred==y).sum(1);bound=lower(a,y,tick);pair=two_rows(a,y)
        assert np.all(correct[np.maximum(bound,pair)[0]>3.60001]<24)
        out.update({k:correct,k+'lower':bound,k+'pair':pair,k+'gap':g,k+'loss':f,k+'w':w})
    return out

def summarize(bank,d,results,prior):
    report=check_bank(bank);base,small=results
    np.testing.assert_allclose(base['courselower'],prior['bounds'],atol=1e-9)
    np.testing.assert_array_equal(base['coursew'],prior['table'][-1])
    def summary(group):
        rows={}
        for k in ARMS:
            y=d[k];pair=group[k+'pair'];bound=group[k+'lower'];c=group[k]
            rows[k]=dict(correct=int(c.sum()),zero=int((bound[0]>3.60001).sum()),margin=int((bound[1]>3.60001).sum()),median=np.median(bound,axis=1).tolist(),pair=(pair>3.60001).sum(1).tolist(),maxgap=float(group[k+'gap'].max()))
        return rows
    report.update(original=summary(base),small=summary(small),cost={k:ci((base[k]-base['conflict'])/24.) for k in ('same','distinct','other')},benefit={k:ci((small[k]-base[k])/24.) for k in ARMS})
    report['conflict_supported']=bool(min(report['cost'][k][1] for k in ('same','distinct'))>0)
    report['bias_supported']=bool(report['benefit']['course'][1]>0)
    return report
