"""Enumerate all 64 latent assignments to check each new observation. Replay in query space."""
from pathlib import Path
import sys
import numpy as np
from train import ROOT,read
from learnupdate_1395.audit import data,infer



def exam(seed,side):
    rng = np.random.default_rng(26050000+seed+side*100)
    x = rng.integers(0,4,size=(16,32,8))
    x[:,:,4:] &= 1
    both = np.tile(x,(1,2,1))
    flips = rng.integers(4,8,(16,32))
    for i,indices in enumerate(flips):
        for j,k in enumerate(indices):
            both[i,j+32,k] = 1-x[i,j,k]
    ops = np.tile(rng.integers(4,8,size=(16,32,127)),(1,2,1))
    leaves = np.tile(rng.integers(0,4,size=(16,32,128)),(1,2,1))
    def solve(table):
        physical = table.copy()%4
        physical[:,4:] += 4
        states = np.take_along_axis(both,physical[:,None,:],2)
        values = np.where(np.take_along_axis(table[:,None,:],leaves,2)==4,4,np.take_along_axis(states,leaves,2))
        bits = np.where(np.take_along_axis(table[:,None,:],ops,2)==4,4,np.take_along_axis(states,ops,2))
        for width in (64,32,16,8,4,2,1):
            mask = bits[:,:,width-1:2*width-1]
            values = np.where(mask==4,4,np.where(mask,values[:,:,1::2],values[:,:,::2]))
        return values
    return lambda table:solve(table)[:,:,0]


def count(a,b):
    return int(np.count_nonzero(np.asarray(a)!=b))


def same(a,b):
    return int(np.sum(np.all(a==b,axis=1)))


def verify_trace(keys,record,cases,order,shift):
    gram = keys@keys.T
    scores = np.zeros((16,32,4))
    rows = np.arange(16)
    worst = 0.
    for t in range(24):
        for op in range(4):
            for j,(_,x,l,r,_,bad) in enumerate(cases):
                y = bad[:,t,op]
                if shift:
                    y = y[rows-1]
                v = x[:,t,op]
                match = v[:,:4]==y[:,None]
                likelihood = np.where(v[:,None,None,4:],match[:,None,:,None],match[:,:,None,None]).astype(float)
                inds = np.column_stack((order[rows,j,l[:,t,op]],order[rows,j,r[:,t,op]],order[:,j,4+op]))
                s = scores[rows[:,None],inds]
                weights = np.exp(s-s.max(-1,keepdims=True))
                a,b,g = (weights/weights.sum(-1,keepdims=True)).transpose(1,0,2)
                da = np.einsum('nijk,nj,nk->ni',likelihood,b,g)
                db = np.einsum('nijk,ni,nk->nj',likelihood,a,g)
                dg = np.einsum('nijk,ni,nj->nk',likelihood,a,b)
                dz = np.log(.05+np.stack((da,db,dg),1))
                scores += .7*np.einsum('bkm,bka->bma',gram[inds],dz-dz.sum(-1,keepdims=True)/4)
        if t+1 in (4,12,24):
            archived = np.array(record[str(t+1)])
            gap = abs(scores[rows[:,None,None],order]-archived)
            assert np.isfinite(gap).all()
            worst = max(worst,float(gap.max()))
    assert worst<1.e-6,worst
    return worst


def audit(root):
    fit = read(root/'fit.json')
    assert fit['theta']==read(ROOT.parent/'answerstop_1398/results/fit.json')['theta']
    assert fit['floor']==.05 and fit['rate']==.7
    expected,groups,checks = {},{},{}
    maxgap = 0.
    for seed in (282000,283000):
        raw = read(root/f'{seed}.json.gz')
        assert raw['bytes']==1024 and raw['seed']==seed
        old = read(ROOT.parent/f'axiscue_1405/results/{seed}.json.gz')
        rng = np.random.default_rng(26100000+seed)
        order = np.array([rng.permutation(32) for _ in range(16)]).reshape(-1,4,8)
        assert raw['order']==order.tolist()
        cases = [data(26000000+seed+side*100,4) for side in range(4)]
        truth = np.stack([case[0]%4 for case in cases],axis=1)
        for k in ('joint','random','shallow'):
            assert old['variants'][k]['keys']==fit['bank'][str(seed)][k]
        methods = ('shallow','joint','random','shuffle','exact','blank','batch')
        for method in methods:
            if method not in ('batch','blank'):
                keyname = 'shallow' if method=='shuffle' else method
                keys = np.identity(32) if method=='exact' else np.asarray(old['variants'][keyname]['keys'])
                err = verify_trace(keys,raw['traces'][method],cases,order,method=='shuffle')
                maxgap = max(maxgap,err)
            previous = set()
            for t in (4,12,24):
                if method=='batch':
                    p = np.asarray(raw['batch'][str(t)])
                    for j,(_,x,l,r,_,y) in enumerate(cases):
                        u,v = infer(np.array(fit['theta']),x[:,:t],l[:,:t],r[:,:t],y[:,:t])
                        assert np.max(abs(np.concatenate((u,v),1)-p[:,j]))<1.e-7
                elif method=='blank':
                    p = np.ones((16,4,8,4))/4
                else:
                    s = np.asarray(raw['traces'][method][str(t)])
                    p = np.exp(s-s.max(3,keepdims=True))
                    p /= p.sum(3,keepdims=True)
                table = p.argmax(-1)
                agree = table==truth
                same_set = {(i,j) for i in range(16) for j in range(4) if agree[i,j].all()}
                confident = p.max(-1)>=.95
                scores = []
                for j in range(4):
                    solve = exam(seed,j)
                    scores.append(solve(table[:,j])==solve(truth[:,j]))
                hits = np.asarray(scores).reshape(4,16,2,32)
                expected[f'{seed}/{method}/{t}'] = dict(ok=512-count(table,truth),full=len(same_set),
                    allfour=sum(all((i,j) in same_set for j in range(4)) for i in range(16)),
                    lost=len(previous-same_set),sure=int(confident.sum()),wrong=count(agree[confident],True),
                    correct=int(hits.sum()),pairs=int(hits.all(axis=2).sum()))
                previous = same_set
        z = groups[str(seed)] = {n:expected[f'{seed}/{n}/24'] for n in methods}
        a = z['shallow']
        checks[str(seed)] = dict(recover=a['full']>59 and a['correct']>3999,
            caution=not (a['wrong']+a['lost']),control=all(a['full']>z[k]['full'] for k in ('shuffle','blank','random')),
            gap=z['exact']['full']-a['full']<=1 and z['batch']['full']-a['full']<=4)
    assert expected==read(root/'decisions.json.gz')
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(all(v.values()) for v in checks.values()))
    print('Verified enumerated feedback, replay and tree answers. Largest logit gap',maxgap)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
