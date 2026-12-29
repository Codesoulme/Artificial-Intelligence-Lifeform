"""Replay confirmed history plus one provisional round in query space, from raw paired data."""
from pathlib import Path
import sys
import numpy as np
from train import ROOT,read
from learnupdate_1395.audit import data,simulate


def paired(seed,branch):
    rng = np.random.default_rng(30100000+seed)
    order = np.array([rng.permutation(32) for _ in range(16)]).reshape(-1,4,8)
    locations = rng.permutation(16)%4
    before = [data(30000000+100*j+seed,4) for j in range(4)]
    old = np.stack([z[0] for z in before],1)
    new = old.copy()
    for start in (0,4):
        for i,side in enumerate(locations):
            u,v = rng.permutation(4)[:2]+start
            new[i,side,u],new[i,side,v] = old[i,side,v],old[i,side,u]
    assert ((old!=new).sum(2).sum(1)==4).all()
    after = []
    for j in range(4):
        _,x,l,r,good,bad = data(30010000+100*j+seed,4)
        current = new[:,j] if branch=='change' else old[:,j]
        y = np.array([simulate(*vals) for vals in zip(current,x,l,r)])
        flipped = np.where(good!=bad,(y+bad-good+4)%4,y)
        assert (flipped!=y).sum()==16
        if branch.startswith('noise'):
            span = int(branch[5:])
            alternate = np.array([simulate(*vals) for vals in zip(new[:,j],x,l,r)])
            flipped[:,:span] = (alternate[:,:span]+bad[:,:span]-good[:,:span])%4
        after.append((current,x,l,r,y,flipped))
    return order,[before,after],old%4,new%4


def step(scores,gram,inds,v,y,mask=None):
    s = scores[np.arange(16)[:,None],inds]
    p = np.exp(s-s.max(-1,keepdims=True))
    p /= p.sum(-1,keepdims=True)
    outcomes = np.where(v[:,None,None,4:],v[:,None,:4,None],v[:,:4,None,None])
    dist = np.einsum('nijkc,ni,nj,nk->nc',np.eye(4)[outcomes],p[:,0],p[:,1],p[:,2])
    likelihood = (outcomes==y[:,None,None,None]).astype(float)
    a,b,g = (.98*p+.005).transpose(1,0,2)
    da = np.einsum('nijk,nj,nk->ni',likelihood,b,g)
    db = np.einsum('nijk,ni,nk->nj',likelihood,a,g)
    dg = np.einsum('nijk,ni,nj->nk',likelihood,a,b)
    posterior = (.98*p+.005)*(.05+np.stack((da,db,dg),1))**.7
    dz = np.log(posterior)-s
    ds = np.einsum('bkm,bka->bma',gram[inds],dz-dz.mean(-1,keepdims=True))
    if mask is None:
        scores += ds
    else:
        scores[mask] += ds[mask]
    return dist


def events(parts,order):
    out = []
    row = np.arange(16)
    for section in parts:
        for t in range(24):
            seq = []
            for k in range(4):
                for j,(_,x,l,r,truth,obs) in enumerate(section):
                    ids = np.column_stack((order[row,j,l[:,t,k]],order[row,j,r[:,t,k]],order[:,j,4+k]))
                    seq.append((ids,x[:,t,k],obs[:,t,k],truth[:,t,k]))
            out.append(seq)
    return out


def audit(root):
    fit = read(root/'fit.json')
    folder = ROOT.parent/'skipcheck_1410/results'
    base = read(folder/'fit.json')
    assert all(fit[k]==base[k] for k in ['bank','floor','threshold','rate','hazard'])
    expected,groups,checks = {},{},{}
    for seed in (282000,283000):
        keys = np.array(fit['bank'][str(seed)])
        gram = keys@keys.T
        locked = read(folder/f'{seed}.json.gz')
        logs = read(root/f'{seed}.json.gz')
        summary = {}
        for branch in ('static','change','noise3','noise9','noise15'):
            order,parts,_,_ = paired(seed,branch)
            stream = events(parts,order)
            initial = np.zeros((16,32,4))
            for batch in stream[:24]:
                for ids,x,obs,_ in batch:
                    step(initial,gram,ids,x,obs)
            future = stream[24:]
            choices = locked[branch]['choices']['optional']
            assert choices==fit['schedule'][str(seed)][branch]
            hit = np.array(choices).reshape(24,16)
            truth = np.array([[record[3] for record in seq] for seq in future])
            rng = np.random.default_rng(31000000+seed)
            flip = rng.random((24,16,16))<.10
            noisy = (truth+np.where(flip,rng.integers(1,4,(24,16,16)),0))%4
            ref = np.asarray(locked[branch]['local'])
            correct = (ref.max(2)>=.8)&(ref.argmax(2)==truth.reshape(384,16))
            for method in ('none','append','append_bad','replace','noisy'):
                responses = noisy if method in ('noisy','append_bad') else truth
                append = method.startswith('append')
                fixed = initial.copy()
                results = []
                cnt,bad = 0,0
                for t in range(24):
                    if t>=2 and method!='none':
                        for k,(ids,x,obs,gold) in enumerate(future[t-2]):
                            use = hit[t-2]==k
                            y = responses[t-2,k]
                            cnt += int(use.sum())
                            bad += int((use&(y!=gold)).sum())
                            if append:
                                if use.any():
                                    step(fixed,gram,ids,x,y,use)
                            else:
                                step(fixed,gram,ids,x,np.where(use,y,obs))
                    if append or method=='none':
                        live = fixed
                    else:
                        live = fixed.copy()
                        if t:
                            for ids,x,obs,_ in future[t-1]:
                                step(live,gram,ids,x,obs)
                    for ids,x,obs,_ in future[t]:
                        results.append(step(live,gram,ids,x,obs))
                p = np.asarray(results)
                outputs = logs[branch][method]
                assert abs(p.max(2)-outputs['peak']).max()<1.e-7
                pred = np.where(p.max(2)>=.8,p.argmax(2),4)
                assert pred.tolist()==outputs['pred']
                right = pred==truth.reshape(384,16)
                errors = int((~right&(pred<4)).sum())
                skip = int((pred==4).sum())
                count = int((hit>=0).sum()) if method!='none' else 0
                price = 5*errors+skip
                row = dict(checks=count,delivered=cnt,bad=bad,wrong=errors,wait=skip,
                    saved=int((right&~correct).sum()),lost=int((correct&~right).sum()),cost=price,net4=4*price+count)
                expected[f'{seed}/{branch}/{method}'] = row
                summary[branch+'/'+method] = row
        groups[str(seed)] = summary
        def cost(method):
            return sum(v['net4'] for k,v in summary.items() if k.split('/')[1]==method)
        checks[str(seed)] = dict(clean=cost('none')>cost('replace'),robust=cost('none')>cost('noisy'),
            compare=cost('append')>=cost('replace') and cost('append_bad')>=cost('noisy'),
            stable=max(summary[b+'/'+m]['cost']-summary[b+'/none']['cost'] for b in ('change','static') for m in ('replace','noisy'))<=10)
    assert read(root/'decisions.json.gz')==expected
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(all(v.values()) for v in checks.values()))
    print('Verified delayed delivery, committed prefix, provisional events and future costs.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
