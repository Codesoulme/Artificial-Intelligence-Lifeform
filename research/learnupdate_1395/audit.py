"""Recreate data and compute the learned posterior with explicit scatter-adds."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np
from train import ROOT,read


def data(seed,n):
    r = np.random.default_rng(seed)
    cols = np.array([r.permutation(n) for _ in range(32)]).reshape(2,16,n)
    truth = np.concatenate((cols[0],n+cols[1]),1)
    x = r.integers(0,4,(16,24,n,2*n))
    x[...,n:] &= 1
    l = np.array([r.permutation(n) for _ in range(24*16)]).reshape(24,16,n).transpose(1,0,2)
    shifts = r.integers(1,n,size=(16,24))
    right = np.array([[np.roll(seq,-s) for seq,s in zip(group,delta,strict=True)]
                      for group,delta in zip(l,shifts,strict=True)])
    y = np.array([simulate(m,s,a,b) for m,s,a,b in zip(truth,x,l,right,strict=True)])
    noisy = y.copy()
    index = r.integers(n,size=16)
    flips = r.integers(1,4,size=16)
    for i,j in enumerate(index):
        noisy[i,0,j] = (y[i,0,j]+flips[i])%4
    return truth,x,l,right,y,noisy


def simulate(table,x,left,right):
    n = x.shape[-1]//2
    out = []
    for state,a,b in zip(x,left,right,strict=True):
        out.append([v[table[h if v[table[n+i]]==0 else j]] for i,(v,h,j) in
                    enumerate(zip(state,a,b,strict=True))])
    return np.array(out)


def infer(theta,x,l,r,y):
    n = l.shape[-1]
    size = len(l)
    e = np.exp(theta)
    floor,mix = e[2:]/(1+e[2:])
    f = np.full((size,n,n),1./n)
    o = f.copy()
    u,v = np.zeros_like(f),np.zeros_like(o)
    match = (x[...,:n]==y[...,None]).astype(float)
    bit = x[...,n:]
    i = np.arange(size)[:,None,None]
    for _ in range(6):
        prob = (bit*o[:,None]).sum(-1,keepdims=True)
        a = (match*f[i,l]).sum(-1,keepdims=True)
        b = (match*f[i,r]).sum(-1,keepdims=True)
        df = np.zeros_like(f)
        np.add.at(df,(i,l),np.log(floor+prob*b+(1-prob)*match))
        np.add.at(df,(i,r),np.log(floor+prob*match+(1-prob)*a))
        do = np.log(floor+np.where(bit,b,a)).sum(1)
        u = mix*u+(1-mix)*e[0]*df
        v = mix*v+(1-mix)*e[1]*do
        f,o = [np.exp(z-z.max(2,keepdims=True)) for z in (u,v)]
        for w in (f,o):
            for _ in range(6):
                w /= w.sum(1,keepdims=True)
                w /= w.sum(2,keepdims=True)
    return f,o


def check_loss(fit):
    tasks = []
    for n in (4,6):
        _,x,l,r,y,bad = data(13950001+int(n==6),n)
        obs = y[:,:12].copy()
        obs[1::2] = bad[1::2,:12]
        tasks.append((n,(x[:,:12],l[:,:12],r[:,:12],obs),x[:,12:16],l[:,12:16],r[:,12:16],y[:,12:16]))
    def loss(theta):
        errors = []
        for n,support,x,l,r,y in tasks:
            f,o = infer(theta,*support)
            hit = x[...,:n]==y[...,None]
            i = np.arange(16)[:,None,None]
            q = (o[:,None]*x[...,n:]).sum(-1)
            z = (hit*((1-q[...,None])*f[i,l]+q[...,None]*f[i,r])).sum(-1)
            errors.append(-np.log(z+1.e-9).mean())
        return np.mean(errors)
    theta = np.array([0.,0.,-2.,0.])
    m,v = np.zeros(4),np.zeros(4)
    assert len(fit['trace'])==32
    for j,row in enumerate(fit['trace'],1):
        assert np.allclose(theta,row['theta'],atol=1.e-10,rtol=0)
        grad = np.array(row['grad'])
        if j in (1,16,32):
            assert abs(row['loss']-loss(theta))<1.e-9
            ref = [(loss(theta+d)-loss(theta-d))/2.e-4 for d in 1.e-4*np.eye(4)]
            assert np.max(abs(grad-ref))<1.e-6
        m,v = .9*m+.1*grad,.999*v+.001*grad**2
        theta -= .08*(m/(1-.9**j))/(np.sqrt(v/(1-.999**j))+1.e-8)
    assert np.allclose(theta,fit['theta'],atol=1.e-10,rtol=0)
    assert abs(loss(theta)-fit['loss'])<1.e-9


def fresh(seed,n):
    rng = np.random.default_rng(seed+50000)
    states = rng.integers(4,size=(16,32,2*n))
    states[:,:,n:] %= 2
    flip = rng.integers(n,2*n,size=(16,32))
    queries = rng.integers(n,2*n,size=(16,32,127))
    leaves = rng.integers(n,size=(16,32,128))
    both = np.tile(states,(1,2,1))
    for i,row in enumerate(flip):
        for j,col in enumerate(row):
            both[i,j+32,col] = 1-both[i,j,col]
    def solve(table):
        values = np.take_along_axis(both,table[:,None,:],2)
        result = np.take_along_axis(values,np.tile(leaves,(1,2,1)),axis=2)
        switches = np.take_along_axis(values,np.tile(queries,(1,2,1)),axis=2)
        for width in (64,32,16,8,4,2,1):
            result = np.where(switches[:,:,width-1:2*width-1],result[:,:,1::2],result[:,:,::2])
        return result[:,:,0]
    return solve


def audit(root):
    fit = read(root/'fit.json')
    check_loss(fit)
    expected,groups,checks = {},{},{}
    for seed in (282000,283000):
        results = read(root/f'{seed}.json.gz')['results']
        totals = {}
        for n in (8,12):
            key = 13951000+seed+n
            truth,x,l,r,y,bad = data(key,n)
            solve = fresh(key,n)
            gold = solve(truth)
            for k in (12,24):
                for fault,labels in enumerate((y,bad)):
                    name = f'{n}/{k}/{fault}'
                    obs = labels[:,:k]
                    f,o = infer(np.array(fit['theta']),x[:,:k],l[:,:k],r[:,:k],obs)
                    maps = np.c_[f.argmax(2),o.argmax(2)+n]
                    assert maps.tolist()==results[name]['learn']['table']
                    for mode in ('learn','init','fixed','shuffle','adam'):
                        record = results[name][mode]
                        table = np.array(record['table'])
                        assert record['pair_bytes']==4*n
                        out = solve(table)
                        old = solve(np.repeat(table[1::2],2,axis=0))[::2]
                        assert out.tolist()==record['answers']
                        assert out[::2].tolist()==record['before']==record['after']
                        assert old.tolist()==record['overwrite']
                        for i,row in enumerate(table):
                            miss = int(np.count_nonzero(simulate(row,x[i,:k],l[i,:k],r[i,:k])!=obs[i]))
                            agree = row==truth[i]
                            correct = int(all(agree))
                            accept = int(sorted(row)==list(range(2*n)) and miss<2)
                            hits = out[i]==gold[i]
                            counts = dict(full=correct,fact=int(all(agree[:n])),op=int(all(agree[n:])),
                                approved=correct*accept,wrong=(1-correct)*accept,pending=1-accept,miss=miss,
                                pairs=int(sum(hits[:32]&hits[32:])),answers=int(sum(hits)))
                            if not i%2:
                                counts.update(retained=1,returned=int(sum(hits)),overwrite=int(sum(old[i//2]==gold[i])))
                            expected[f'{seed}/{name}/{mode}/{i}'] = counts
                            for size in (n,'all'):
                                totals.setdefault(f'{size}/{k}/{fault}/{mode}',Counter()).update(counts)
        groups[str(seed)] = totals
        nums = [totals['all/12/1/'+m]['full'] for m in ('init','fixed','shuffle','adam')]
        z = totals['all/12/1/learn']
        checks[str(seed)] = dict(recovery=z['full']>27,correct=z['approved']>27,safe=not z['wrong'],
            retained=z['retained']==16,advantage=z['full']>max(nums[:3]),competitive=z['full']>=nums[3])
    assert read(root/'decisions.json.gz')==expected
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(all(z.values()) for z in checks.values()))
    print('Checked training, transfers, interventions and return queries.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
