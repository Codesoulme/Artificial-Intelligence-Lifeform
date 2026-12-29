"""Check each pre-feedback prediction by enumeration and score matched histories independently."""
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


def replay(keys,record,parts,order,method):
    gram = keys@keys.T
    scores = np.zeros((16,32,4))
    rows = np.arange(16)
    worst = 0.
    for t in range(48):
        for op in range(4):
            for j,(_,x,l,r,_,bad) in enumerate(parts[t//24]):
                q = t%24
                y = bad[:,q,op]
                v = x[:,q,op]
                match = v[:,:4]==y[:,None]
                likelihood = np.where(v[:,None,None,4:],match[:,None,:,None],match[:,:,None,None]).astype(float)
                inds = np.column_stack((order[rows,j,l[:,q,op]],order[rows,j,r[:,q,op]],order[:,j,4+op]))
                s = scores[rows[:,None],inds]
                weights = np.exp(s-s.max(-1,keepdims=True))
                p = weights/weights.sum(-1,keepdims=True)
                if t>=24:
                    outcomes = np.where(v[:,None,None,4:],v[:,None,:4,None],v[:,:4,None,None])
                    dist = np.einsum('nijkc,ni,nj,nk->nc',np.eye(4)[outcomes],p[:,0],p[:,1],p[:,2])
                    gap = abs(dist-record[16*q+4*op+j]).max()
                    assert np.isfinite(gap)
                    worst = max(worst,float(gap))
                if method=='local':
                    p = .98*p+.005
                a,b,g = p.transpose(1,0,2)
                da = np.einsum('nijk,nj,nk->ni',likelihood,b,g)
                db = np.einsum('nijk,ni,nk->nj',likelihood,a,g)
                dg = np.einsum('nijk,ni,nj->nk',likelihood,a,b)
                posterior = p*(.05+np.stack((da,db,dg),1))**.7
                dz = np.log(posterior)-s
                scores += np.einsum('bkm,bka->bma',gram[inds],dz-dz.sum(-1,keepdims=True)/4)
    assert worst<1.e-7,worst
    return worst


def audit(root):
    fit = read(root/'fit.json')
    src = read(ROOT.parent/'mirrorcost_1408/results/fit.json')
    assert fit==dict(**src,rule=read(ROOT.parent/'checkcost_1409/results/fit.json'))
    expected,groups,checks = {},{},{}
    maxgap = 0.
    for seed in (282000,283000):
        model = fit['rule'][str(seed)]
        logs = read(root/f'{seed}.json.gz')
        branches = ['change','noise3','noise9','noise15','static']
        keys = np.array(fit['bank'][str(seed)])
        summary = {}
        for branch in branches:
            order,parts,_,_ = paired(seed,branch)
            for kind in ('local','accumulate'):
                maxgap = max(maxgap,replay(keys,logs[branch][kind],parts,order,kind))
            if branch.startswith('noise'):
                n = int(branch[5:])
                for m,selection in logs[branch]['choices'].items():
                    assert selection[:n*16]==logs['change']['choices'][m][:n*16]
            fast = np.asarray(logs[branch]['local'])
            slow = np.asarray(logs[branch]['accumulate'])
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
            values = pack(np.einsum('ijk,k->ij',x,model['w']))
            z = pack(cost)
            risk = np.where(z==1,1,np.clip(values,0,5))
            items = {'optional':(risk,model['risk'],.25),'force':(risk,model['risk'],-1),
                     'low':(pack(u),model['uncertain'],.05),'first':((z==1).astype(float),[1.]*16,0),
                     'oracle':(z,z.max(axis=1),0)}
            for method,(score,levels,price) in items.items():
                chosen = []
                for j,row in enumerate(score):
                    choice = -1
                    for col,val in enumerate(row):
                        limit = levels[j] if method=='oracle' else levels[col]
                        if val>=limit and val>price:
                            choice = col
                            break
                    chosen.append(choice)
                if method!='oracle':
                    assert chosen==logs[branch]['choices'][method]
                for label,lo,hi in [('opening',0,48),('closing',240,384),('all',0,384)]:
                    picks = [z[i,chosen[i]] for i in range(lo,hi) if chosen[i]>=0]
                    base = int(z[lo:hi].sum())
                    paid = len(picks)
                    row = dict(before=base,checks=paid,errors=picks.count(5),wait=picks.count(1),unused=picks.count(0),
                               gross=int(sum(picks)),net4=4*(base-int(sum(picks)))+paid)
                    expected[f'{seed}/{branch}/{method}/{label}'] = row
                summary[branch+'/'+method] = row
        groups[str(seed)] = summary
        def agg(m,k):
            return sum(summary[s+'/'+m][k] for s in branches)
        static = summary['static/optional']
        checks[str(seed)] = dict(gain=agg('optional','net4')<min(agg(m,'net4') for m in ['low','first','force']),
            stable=static['checks']<=min(96,4*static['gross']),
            retain=agg('optional','errors')*10>=agg('force','errors')*9,
            benefit=all(summary[s+'/optional']['checks']<4*summary[s+'/optional']['gross'] for s in branches[:-1]))
    assert read(root/'decisions.json.gz')==expected
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(all(v.values()) for v in checks.values()))
    print('Verified new streams, frozen policies, matched prefixes and optional checks',maxgap)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
