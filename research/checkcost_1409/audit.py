"""Recreate features using lagged feedback and verify choices by an independent ridge fit."""
from pathlib import Path
import sys
import numpy as np
from train import ROOT,read
from learnupdate_1395.audit import data,simulate


def paired(seed,branch):
    rng = np.random.default_rng(28100000+seed)
    order = np.array([rng.permutation(32) for _ in range(16)]).reshape(-1,4,8)
    locations = rng.permutation(16)%4
    before = [data(28000000+100*j+seed,4) for j in range(4)]
    old = np.stack([z[0] for z in before],1)
    new = old.copy()
    for start in (0,4):
        for i,side in enumerate(locations):
            u,v = rng.permutation(4)[:2]+start
            new[i,side,u],new[i,side,v] = old[i,side,v],old[i,side,u]
    assert ((old!=new).sum(2).sum(1)==4).all()
    after = []
    for j in range(4):
        _,x,l,r,good,bad = data(28010000+100*j+seed,4)
        current = new[:,j] if branch=='change' else old[:,j]
        y = np.array([simulate(*vals) for vals in zip(current,x,l,r)])
        flipped = np.where(good!=bad,(y+bad-good+4)%4,y)
        assert (flipped!=y).sum()==16
        if branch=='mislead':
            alternate = np.array([simulate(*vals) for vals in zip(new[:,j],x,l,r)])
            flipped[:,:6] = (alternate[:,:6]+bad[:,:6]-good[:,:6])%4
        after.append((current,x,l,r,y,flipped))
    return order,[before,after],old%4,new%4


def samples(seed):
    logs = read(ROOT.parent/f'mirrorcost_1408/results/{seed}.json.gz')
    ret = {}
    for branch in ('static','change','mislead'):
        _,parts,_,_ = paired(seed,branch)
        fast = np.asarray(logs['traces'][branch]['local'])
        slow = np.asarray(logs['traces'][branch]['accumulate'])
        truth = np.asarray([part[4][:,i,j] for i in range(24) for j in range(4) for part in parts[1]])
        feedback = np.asarray([part[5][:,i,j] for i in range(24) for j in range(4) for part in parts[1]])
        past = []
        for raw in (fast,slow):
            history = np.zeros_like(truth,dtype=float)
            surprise = 1-np.take_along_axis(raw,feedback[...,None],2)[...,0]
            for t in range(4,384):
                history[t] = (3*history[t-4]+surprise[t-4])/4
            past.append(history)
        a,b = past
        u,v = 1-np.max(fast,2),1-np.max(slow,2)
        d = abs(fast-slow).sum(2)/2
        m = np.not_equal(fast.argmax(2),slow.argmax(2))
        x = np.stack((np.ones_like(u),u,v,d,m,a,b,u*a,u*b,d*a,d*b,m*a,m*b,a*b,u*u,v*v),2)
        cost = np.where(fast.max(2)>=.8,np.where(fast.argmax(2)==truth,0,5),1)
        def pack(arr):
            return np.concatenate(np.split(arr,24),axis=1).T
        ret[branch] = (x,pack(u),pack(cost))
    return ret


def values(sample,w):
    x,u,cost = sample
    pred = np.einsum('ijk,k->ij',x,w)
    z = np.concatenate(np.split(pred,24),axis=1).T
    return np.where(cost==1,1,np.minimum(5,np.maximum(0,z)))


def audit(root):
    fit = read(root/'fit.json')
    sets = {k:samples(k) for k in (282000,283000)}
    expected,groups,checks = {},{},{}
    for seed,src in [(282000,283000),(283000,282000)]:
        model = fit[str(seed)]
        assert model['source']==src
        rows,targets = [],[]
        for x,_,cost in sets[src].values():
            view = np.concatenate(np.split(cost.T,24,axis=1),axis=0)
            rows.extend(x[view!=1])
            targets.extend(view[view!=1])
        w = np.linalg.lstsq(np.vstack((rows,np.eye(16))),np.r_[targets,np.zeros(16)],rcond=None)[0]
        assert abs(w-model['w']).max()<1.e-8
        for name in ('risk','uncertain'):
            scores = np.vstack([values(v,w) if name=='risk' else v[1] for v in sets[src].values()])
            level = 0.
            for i in range(15,-1,-1):
                assert abs(model[name][i]-level)<1.e-8
                z = scores[:,i]
                pool = z.copy() if i==15 else np.where(z<level,pool,z)
                level = pool.sum()/len(pool)
        report = read(root/f'{seed}.json.gz')
        random = np.random.default_rng(29000000+seed).integers(0,16,384)
        summary = {}
        for branch,sample in sets[seed].items():
            x,low,cost = sample
            risk = values(sample,w)
            assert abs(risk-report[branch]['risk']).max()<1.e-8
            criteria = dict(risk=risk>=model['risk'],uncertain=low>=model['uncertain'],first=cost==1,
                            oracle=cost==cost.max(1,keepdims=True),random=np.arange(16)==random[:,None])
            for mode,mask in criteria.items():
                mask[:,-1] = True
                idx = mask.argmax(1)
                assert report[branch]['choices'][mode]==idx.tolist()
                selected = np.take_along_axis(cost,idx[:,None],1)[:,0]
                assert report[branch]['saved'][mode]==selected.tolist()
                for key,lo,hi in [('early',0,96),('late',96,384),('all',0,384)]:
                    error = int((selected[lo:hi]==5).sum())
                    wait = int((selected[lo:hi]==1).sum())
                    amount = error*5+wait
                    total = int(cost[lo:hi].sum())
                    row = dict(before=total,checks=hi-lo,errors=error,wait=wait,unused=hi-lo-error-wait,
                        gross=amount,net4=4*total+hi-lo-4*amount)
                    expected[f'{seed}/{branch}/{mode}/{key}'] = row
                summary[branch+'/'+mode] = row
        for method in ('random','risk','first','uncertain'):
            assert report['change']['choices'][method][:96]==report['mislead']['choices'][method][:96]
        groups[str(seed)] = summary
        def gross(method):
            return summary['change/'+method]['gross']+summary['mislead/'+method]['gross']
        checks[str(seed)] = dict(improve=gross('risk')>max(gross(k) for k in ['random','uncertain','first']),
            cost=min(summary[s+'/risk']['gross'] for s in ['change','mislead'])>96,
            overall=gross('risk')+summary['static/risk']['gross']>288)
    assert read(root/'decisions.json.gz')==expected
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(all(v.values()) for v in checks.values()))
    print('Verified lagged feedback, cross-fit, stopping choices and verification costs.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
