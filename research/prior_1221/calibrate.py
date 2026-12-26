"""T1221. One input-only least-norm correction to the last feed-forward layer."""
from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'margin_1220'))
import margin
from margin import ctx,net,prior,init,history,learn,fingerprint,blind,OPTIONS,common,local
ARMS=('free','protected')
KEY='b4.down'


def stop():
    margin.stop()
    if any((d/'STOP').exists() for d in (HERE,HERE/'results',HERE/'evidence',margin.HERE/'results')):
        raise SystemExit('STOP')


def questions(seed):
    new=set();old=set()
    for end in (24,48,72,96):
        stop()
        rows=ctx.archive(f'{seed}-cue-s{end}/train.json')['records']
        assert len(rows)==24
        for r in rows:
            new.update(tuple(row[1]) for row in r['rows'][:2])
            old.add(tuple(r['rows'][2][1]))
    assert len(new)==8 and len(old)==16 and not new&old
    return sorted(new),sorted(old)


def forward(p,inputs,k=None):
    # Tap the existing fourth block without changing its arithmetic.
    found={}
    def gelu(x):
        a=net.gelu(x)
        found['features']=a.v[:,-1].copy()
        return a
    def block(x,weights,i):
        if i!=4:return net.block(x,weights,i)
        out=local(net.block,gelu=gelu)(x,weights,i)
        found['leaf']=net.Tensor(out.v.copy(),track=k is not None)
        return found['leaf']
    def last(x,end):
        assert (end==2).all()
        found['last']=net.final_positions(x,end)
        return found['last']
    model=local(net.forward,block=block,final_positions=last)
    scores=model(p,blind(np.asarray(inputs)[:,None,:]),mode='off',tick=stop)['scores'][:,0]
    if k is not None:
        weights=p['tokens'][list(OPTIONS)]
        (found['last']@(weights[k]-weights[3])[:,None]).sum().backward(stop)
        g=found['leaf'].g
        assert not g[:,:-1].any()
        return scores,found['features'],g[:,-1].copy()
    return scores,found['features']


def gaps(z):return z[:,:3]-z[:,3:4]


def response(x,d,delta):
    return ((x@delta)[:,None,:]*d).sum(-1)


def build(p,seed,arm,verify=False):
    assert arm in ARMS
    new,old=questions(seed)
    double={k:v.astype(float) for k,v in p.items()}
    _,anchors=forward(double,old)
    cols=[forward(double,new,k) for k in range(3)]
    z,x,_=cols[0]
    assert all(np.array_equal(z,a) and np.array_equal(x,b) for a,b,_ in cols)
    d=np.stack([v for _,_,v in cols],axis=1)
    _,s,v=np.linalg.svd(anchors,full_matrices=False)
    basis=v[s>s[0]*1e-10]
    safe=x-(x@basis.T)@basis
    # An orthonormal change of coordinates preserves the nonzero singular values.
    q,r=np.linalg.qr((safe if arm=='protected' else x).T,mode='reduced')
    jac=(r.T[:,None,:,None]*d[:,:,None,:]).reshape(24,-1)
    coeff,_,rank,sv=np.linalg.lstsq(jac,-gaps(z).ravel(),rcond=1e-10)
    delta=q@coeff.reshape(len(q.T),net.D)
    residual=float(abs(response(x,d,delta)+gaps(z)).max())
    shift=float(abs(anchors@delta).max())
    assert rank==24 and residual<=1e-7 and (arm=='free' or shift<=1e-7)
    value=(double[KEY]+delta).astype(np.float32)
    value.flags.writeable=False
    adjusted={**p,KEY:value}
    assert {k for k in p if not np.array_equal(p[k],adjusted[k])}=={KEY}
    report=dict(new=new,old=old,rank=int(rank),singular=sv.tolist(),protectedRank=len(basis),
                linear=residual,shift=shift,norm=float(np.linalg.norm(delta)),endpoint=fingerprint(adjusted))
    if verify:
        errors=[]
        random=np.random.default_rng(seed).standard_normal(delta.shape)
        for raw in (delta,random):
            direction=raw/np.linalg.norm(raw)
            values=[net.forward({**double,KEY:double[KEY]+a*1e-5*direction},
                      blind(np.array(new)[:,None,:]),mode='off',tick=stop)['scores'][:,0] for a in (-1,1)]
            err=abs((gaps(values[1])-gaps(values[0]))/2e-5-response(x,d,direction))
            assert err.max()<=1e-7
            errors.append(err.tolist())
        report['errors']=errors
    return adjusted,report
