"""Reconstruct decisions, historical disagreement groups and delayed updates in query space."""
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


def step(scores,gram,inds,v,y,mix=True):
    s = scores[np.arange(16)[:,None],inds]
    p = np.exp(s-s.max(-1,keepdims=True))
    p /= p.sum(-1,keepdims=True)
    outcomes = np.where(v[:,None,None,4:],v[:,None,:4,None],v[:,:4,None,None])
    dist = np.einsum('nijkc,ni,nj,nk->nc',np.eye(4)[outcomes],p[:,0],p[:,1],p[:,2])
    likelihood = (outcomes==y[:,None,None,None]).astype(float)
    prior = .98*p+.005 if mix else p
    a,b,g = prior.transpose(1,0,2)
    da = np.einsum('nijk,nj,nk->ni',likelihood,b,g)
    db = np.einsum('nijk,ni,nk->nj',likelihood,a,g)
    dg = np.einsum('nijk,ni,nj->nk',likelihood,a,b)
    posterior = prior*(.05+np.stack((da,db,dg),1))**.7
    dz = np.log(posterior)-s
    ds = np.einsum('bkm,bka->bma',gram[inds],dz-dz.mean(-1,keepdims=True))
    scores += ds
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


def review_data(seed,future,hit,offset=0):
    truth = np.asarray([[z[3] for z in batch] for batch in future])
    rng = np.random.default_rng(31000000+seed)
    flip = rng.random((24,16,16))<.10
    noisy = (truth+np.where(flip,rng.integers(1,4,(24,16,16)),0))%4
    categories = np.full((22,16),-1)
    for i in range(16):
        history = [[] for _ in range(4)]
        for r in range(22):
            j = hit[r,i]
            if j<0:
                continue
            agree = future[r][j][2][i]==noisy[r,j,i]
            past = [oops for t,oops in history[(j+offset)%4] if t>=r-6]
            if not agree:
                categories[r,i] = min(3,1+sum(past)) if past else 0
            history[j%4].append((r,not agree))
    return truth,noisy,categories


def check_fit(fit,folder):
    stats = np.zeros((4,2),int)
    for seed in (282000,283000):
        ref = read(folder/f'{seed}.json.gz')
        for branch,info in ref.items():
            order,parts,_,_ = paired(seed,branch)
            future = events(parts,order)[24:]
            hit = np.asarray(info['choices']['optional']).reshape(24,16)
            truth,noisy,groups = review_data(seed,future,hit)
            for r,i in np.argwhere(groups>=0):
                j = hit[r,i]
                correct = truth[r,j,i]==noisy[r,j,i]
                stats[groups[r,i],int(correct)] += 1
    assert stats[:,1].tolist()==fit['hits'] and stats.sum(1).tolist()==fit['counts']
    assert ((1+stats[:,1])/(2+stats.sum(1))).tolist()==fit['policy']
    assert (stats[:,1].sum()+1)/(stats.sum()+2)==fit['pooled']


def schedule(stream,gram,model):
    forecasts = []
    for mix in (True,False):
        state = np.zeros((16,32,4))
        for batch in stream[:24]:
            for ids,x,obs,_ in batch:
                step(state,gram,ids,x,obs,mix)
        values = [step(state,gram,ids,x,obs,mix) for batch in stream[24:] for ids,x,obs,_ in batch]
        forecasts.append(np.array(values))
    fast,slow = forecasts
    feedback = np.array([obs for batch in stream[24:] for _,_,obs,_ in batch])
    past = []
    for raw in (fast,slow):
        history = np.zeros_like(feedback,dtype=float)
        surprise = 1-np.take_along_axis(raw,feedback[...,None],2)[...,0]
        for t in range(4,384):
            history[t] = (3*history[t-4]+surprise[t-4])/4
        past.append(history)
    a,b = past
    u,v = 1-np.max(fast,2),1-np.max(slow,2)
    d = abs(fast-slow).sum(2)/2
    m = np.not_equal(fast.argmax(2),slow.argmax(2))
    x = np.stack((np.ones_like(u),u,v,d,m,a,b,u*a,u*b,d*a,d*b,m*a,m*b,a*b,u*u,v*v),2)
    def pack(arr):
        return np.concatenate(np.split(arr,24),axis=1).T
    values = pack(np.einsum('ijk,k->ij',x,model['w']))
    risk = np.where(pack(fast.max(2))<.8,1,np.clip(values,0,5))
    eligible = (risk>=np.asarray(model['risk']))&(risk>.25)
    chosen = np.where(eligible.any(1),eligible.argmax(1),-1)
    return fast,chosen.reshape(24,16)


def audit(root):
    fit = read(root/'fit.json')
    folder = ROOT.parent/'skipcheck_1410/results'
    base = read(folder/'fit.json')
    assert all(fit[k]==v for k,v in base.items())
    check_fit(fit,folder)
    expected,groups,checks = {},{},{}
    for seed in (282000,283000):
        keys = np.array(fit['bank'][str(seed)])
        gram = keys@keys.T
        logs = read(root/f'{seed}.json.gz')
        summary = {}
        for branch in ('static','change','noise4','noise10','noise16'):
            order,parts,_,_ = paired(seed+2000000,branch)
            stream = events(parts,order)
            initial = np.zeros((16,32,4))
            for batch in stream[:24]:
                for ids,x,obs,_ in batch:
                    step(initial,gram,ids,x,obs)
            future = stream[24:]
            ref,hit = schedule(stream,gram,fit['rule'][str(seed)])
            assert hit.flatten().tolist()==logs[branch]['schedule']
            truth,noisy,level = review_data(seed+2000000,future,hit)
            other = review_data(seed+2000000,future,hit,1)[2]
            correct = (ref.max(2)>=.8)&(ref.argmax(2)==truth.reshape(384,16))
            for method in ('none','hard','pooled','context','shift'):
                fixed = initial.copy()
                results,weights = [],[]
                cnt,bad = 0,0
                for t in range(24):
                    if t>=2 and method!='none':
                        original = fixed.copy()
                        updated = fixed.copy()
                        for k,(ids,x,obs,gold) in enumerate(future[t-2]):
                            use = hit[t-2]==k
                            y = noisy[t-2,k]
                            cnt += int(use.sum())
                            bad += int((use&(y!=gold)).sum())
                            step(original,gram,ids,x,obs)
                            step(updated,gram,ids,x,np.where(use,y,obs))
                        if method in ('context','shift'):
                            index = level if method=='context' else other
                            weight = np.array([fit['policy'][j] if j>=0 else 0. for j in index[t-2]])
                        else:
                            weight = np.full(16,1. if method=='hard' else fit['pooled'])
                        weights.append(weight)
                        fixed = original*(1-weight[:,None,None])+updated*weight[:,None,None]
                    if method=='none':
                        live = fixed
                    else:
                        live = fixed.copy()
                        if t:
                            for ids,x,obs,_ in future[t-1]:
                                step(live,gram,ids,x,obs)
                    for ids,x,obs,_ in future[t]:
                        results.append(step(live,gram,ids,x,obs))
                if weights:
                    assert np.max(abs(np.array(weights)-logs[branch][method]['weights']))<1.e-7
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
        def total(method,k):
            return sum(z[k] for key,z in summary.items() if key.endswith('/'+method))
        checks[str(seed)] = dict(improve=cost('context')<min(cost(k) for k in ['pooled','hard','none','shift']),
            stable=max(summary[s+'/context']['cost']-summary[s+'/none']['cost'] for s in ('change','static'))<=10,
            protect=total('context','lost')<=total('hard','lost'),
            correct=total('context','saved')*10>=total('hard','saved')*9)
    assert read(root/'decisions.json.gz')==expected
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(all(v.values()) for v in checks.values()))
    print('Verified historical calibration, unseen queries and delayed memory costs.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
