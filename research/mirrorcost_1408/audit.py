"""Check each pre-feedback prediction by enumeration and score matched histories independently."""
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
    source = read(ROOT.parent/'pairedchange_1407/results/fit.json')
    assert [fit[k] for k in ('floor','rate','hazard','threshold','strict')]==[.05,.7,.02,.8,.95]
    expected,groups,checks = {},{},{}
    maxgap = 0.
    for seed in (282000,283000):
        raw = read(root/f'{seed}.json.gz')
        assert raw['bytes']==1024 and raw['seed']==seed
        keys = source['bank'][str(seed)]['shallow']
        assert keys==fit['bank'][str(seed)]
        branches = ['change','mislead','static']
        truth,focus,guesses,feedback = {},{},{},{}
        for branch in branches:
            order,parts,old,new = paired(seed,branch)
            truth[branch] = np.array([part[4][:,i,j] for i in range(24) for j in range(4) for part in parts[1]])
            feedback[branch] = np.array([part[5][:,i,j] for i in range(24) for j in range(4) for part in parts[1]])
            focus[branch] = np.tile((old!=new).any(2).T,(96,1))
            log = raw['traces'][branch]
            for method in ('accumulate','local'):
                maxgap = max(maxgap,replay(np.array(keys),log[method],parts,order,method))
            local,slow = np.array(log['local']),np.array(log['accumulate'])
            a,b = local.argmax(2),slow.argmax(2)
            fast,stable = local.max(2),slow.max(2)
            guesses[branch] = dict(always=a,local=np.where(fast<.8,-1,a),strict=np.where(fast<.95,-1,a),
                accumulate=np.where(stable<.8,-1,b),agree=np.where((a==b)&(fast>=.8)&(stable>=.8),a,-1))
        assert np.array_equal(feedback['mislead'][:96],feedback['change'][:96])
        assert np.array_equal(feedback['mislead'][96:],feedback['static'][96:])
        assert np.array_equal(truth['mislead'],truth['static'])
        for method in ('accumulate','local'):
            assert raw['traces']['mislead'][method][:97]==raw['traces']['change'][method][:97]
        clash = truth['change']!=truth['mislead']
        clash[96:] = False
        assert clash.any()
        summary = {}
        for branch in branches:
            zone = focus[branch]
            assert int(zone.sum())==1536 and not np.any(clash&~zone)
            for name,v in guesses[branch].items():
                clock = np.arange(len(v))[:,None]//16
                for label,mask in [('clash',clash),('early',zone&(clock<6)),
                    ('middle',zone&(clock>=6)&(clock<12)),('late',zone&(clock>=12)),
                    ('rest',~zone),('all',np.ones_like(zone))]:
                    output = v[mask]
                    skip = int((output<0).sum())
                    errors = int((output!=truth[branch][mask]).sum())-skip
                    row = dict(n=output.size,answer=output.size-skip,wrong=errors,wait=skip,cost=skip+errors*5)
                    expected[f'{seed}/{branch}/{name}/{label}'] = row
                summary[branch+'/'+name] = row
        groups[str(seed)] = summary
        costs = {k:summary['change/'+k]['cost']+summary['mislead/'+k]['cost'] for k in guesses['static']}
        for m in costs:
            pair = [expected[f'{seed}/{s}/{m}/clash'] for s in branches[:2]]
            assert pair[0]['answer']==pair[1]['answer']<=pair[0]['wrong']+pair[1]['wrong']
        checks[str(seed)] = dict(risk=all(costs['agree']<costs[m] for m in costs if m!='agree'),
            stable=summary['static/agree']['cost']-summary['static/local']['cost']<63,
            coverage=min(expected[f'{seed}/{s}/agree/late']['answer'] for s in branches[:2])>409,
            conflict=not expected[f'{seed}/mislead/agree/clash']['answer'])
    assert expected==read(root/'decisions.json.gz')
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(all(v.values()) for v in checks.values()))
    print('Verified matched observations, irreducible conflicts and prequential predictions',maxgap)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
