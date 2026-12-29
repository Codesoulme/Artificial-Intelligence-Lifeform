"""Enumerate all 64 latent assignments to check each new observation. Replay in query space."""
from pathlib import Path
import sys
import numpy as np
from train import ROOT,read
from learnupdate_1395.audit import data,simulate



def exam(seed,side):
    rng = np.random.default_rng(27050000+seed+side*100)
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


def paired(seed,change):
    rng = np.random.default_rng(27100000+seed)
    order = np.array([rng.permutation(32) for _ in range(16)]).reshape(-1,4,8)
    locations = rng.permutation(16)%4
    before = [data(27000000+100*j+seed,4) for j in range(4)]
    old = np.stack([z[0] for z in before],1)
    new = old.copy()
    for start in (0,4):
        for i,side in enumerate(locations):
            u,v = rng.permutation(4)[:2]+start
            new[i,side,u],new[i,side,v] = old[i,side,v],old[i,side,u]
    assert ((old!=new).sum(2).sum(1)==4).all()
    after = []
    for j in range(4):
        _,x,l,r,good,bad = data(27010000+100*j+seed,4)
        current = new[:,j] if change else old[:,j]
        y = np.array([simulate(*vals) for vals in zip(current,x,l,r)])
        flipped = np.where(good!=bad,(y+bad-good+4)%4,y)
        assert (flipped!=y).sum()==16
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
                if method=='global':
                    scores *= .99
                q = t%24
                y = bad[:,q,op]
                v = x[:,q,op]
                match = v[:,:4]==y[:,None]
                likelihood = np.where(v[:,None,None,4:],match[:,None,:,None],match[:,:,None,None]).astype(float)
                inds = np.column_stack((order[rows,j,l[:,q,op]],order[rows,j,r[:,q,op]],order[:,j,4+op]))
                s = scores[rows[:,None],inds]
                weights = np.exp(s-s.max(-1,keepdims=True))
                p = weights/weights.sum(-1,keepdims=True)
                if method in ('joint','local'):
                    p = .98*p+.005
                a,b,g = p.transpose(1,0,2)
                da = np.einsum('nijk,nj,nk->ni',likelihood,b,g)
                db = np.einsum('nijk,ni,nk->nj',likelihood,a,g)
                dg = np.einsum('nijk,ni,nj->nk',likelihood,a,b)
                posterior = p*(.05+np.stack((da,db,dg),1))**.7
                dz = np.log(posterior)-s
                scores += np.einsum('bkm,bka->bma',gram[inds],dz-dz.sum(-1,keepdims=True)/4)
        if str(t+1) in record:
            gap = abs(scores[rows[:,None,None],order]-record[str(t+1)])
            assert np.isfinite(gap).all()
            worst = max(worst,float(gap.max()))
    assert worst<1.e-6,worst
    return worst


def audit(root):
    fit = read(root/'fit.json')
    source = read(ROOT.parent/'onlinekeys_1406/results/fit.json')
    assert [fit[k] for k in ('floor','rate','hazard','decay')]==[.05,.7,.02,.99]
    expected,groups,checks = {},{},{}
    maxgap = 0.
    for seed in (282000,283000):
        raw = read(root/f'{seed}.json.gz')
        assert raw['bytes']==1024 and raw['seed']==seed
        summary = {}
        for branch in ('change','static'):
            order,parts,old,new = paired(seed,branch=='change')
            assert raw['order']==order.tolist()
            edited = old!=new
            for method in ('accumulate','local','joint','global'):
                key = 'joint' if method=='joint' else 'shallow'
                keys = source['bank'][str(seed)][key]
                assert keys==fit['bank'][str(seed)][key]
                log = raw['traces'][branch][method]
                assert log['24']==raw['traces']['static'][method]['24']
                maxgap = max(maxgap,replay(np.asarray(keys),log,parts,order,method))
                first = np.argmax(log['24'],axis=-1)
                for step in (24,28,32,36,40,48):
                    truth = old if step==24 or branch=='static' else new
                    raw_score = np.asarray(log[str(step)])
                    table = raw_score.argmax(-1)
                    match = table==truth
                    perfect = match.all(axis=2)
                    high = np.sum(np.exp(raw_score-raw_score.max(-1,keepdims=True)),axis=3)<=1/.95
                    hits = []
                    for j in range(4):
                        f = exam(seed,j)
                        hits.append(f(table[:,j])==f(truth[:,j]))
                    correct = np.asarray(hits)
                    row = dict(full=int(perfect.sum()),affected=int(perfect[edited.any(-1)].sum()),
                        edited=64-count(match[edited],True),untouched=448-count(match[~edited],True),
                        damage=count(match[(first==old)&~edited],True),wrong=count(match[high],True),
                        confident=int(high.sum()),correct=int(correct.sum()),
                        pairs=int((correct[:,:,:32]&correct[:,:,32:]).sum()))
                    expected[f'{seed}/{branch}/{method}/{step}'] = row
                summary[f'{branch}/{method}'] = row
        groups[str(seed)] = summary
        a,u = summary['change/local'],summary['static/local']
        checks[str(seed)] = dict(recover=a['affected']>14 and a['correct']>3999,
            preserve=u['full']>62 and a['untouched']>446 and a['damage']<2,safe=not a['wrong']+u['wrong'],
            early=expected[f'{seed}/change/local/36']['edited']>expected[f'{seed}/change/accumulate/36']['edited'],
            comparison=all(summary[k+'/local']['full']>=summary[k+'/global']['full'] for k in ['change','static']))
    assert expected==read(root/'decisions.json.gz')
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(all(v.values()) for v in checks.values()))
    print('Verified paired feedback, posterior updates and answers. Largest logit gap',maxgap)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
