"""Independently rebuild teaching labels and queries. Recount native raw score choices."""
from pathlib import Path
import sys
import numpy as np
from train import ROOT,read
from learnupdate_1395.audit import data,infer



def exam(seed,side):
    rng = np.random.default_rng(25050000+seed+side*100)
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


def replay(record,events):
    keys = np.array(record['keys'])
    assert keys.shape==(32,32) and record['bytes']==512 and np.isfinite(keys).all()
    assert np.linalg.norm(keys,axis=1).max()<1.00001
    # Replay entirely in query space, without the stored memory matrix.
    gram = keys@keys.T
    scores = np.zeros((16,32,4))
    truth = np.full((16,32),4)
    result = []
    for i,(addresses,values) in enumerate(events,1):
        for j,(address,label) in enumerate(zip(addresses,values)):
            truth[j,address] = label
            scores[j] += np.outer(gram[:,address],(np.arange(4)==label)-scores[j,address])
        if i in (8,16,24,28,32):
            saved = np.asarray(record['scores'][len(result)])
            assert saved.shape==scores.shape and abs(scores-saved).max()<2.e-5
            result.append((np.where(saved.max(-1)<.5,4,saved.argmax(-1)),truth.copy()))
    return result


def audit(root):
    fit = read(root/'fit.json')
    assert fit['threshold']==.5 and fit['steps']==240 and fit['batch']==16 and fit['lr']==.002
    assert fit['theta']==read(ROOT.parent/'answerstop_1398/results/fit.json')['theta']
    expected,groups,checks = {},{},{}
    for seed in (282000,283000):
        logs = read(root/f'{seed}.json.gz')
        assert logs['seed']==seed and logs['gap']<1.e-4
        for i,name in enumerate(('train','test')):
            assert logs[name]==[[a,b,c] for a in range(16,20) for b in range(24,28) for c in (34,35)
                                if (a+b+c)%2==i]
        assert fit['axis_weight']==.25
        assert np.shape(logs['stats']['mean'])==(3,128) and min(logs['stats']['scale'])>0
        for feature in ('joint','scale','axis','plain','random','shallow'):
            if feature!='random':
                assert logs['logs'][feature]['gradient_error']<1.e-5
            dim = 129 if feature in ('scale','joint','random') else 128
            assert [np.shape(v) for v in logs['projections'][feature]]==[(dim,4),(dim,4),(dim,2)]
        cases = [data(25000000+seed+100*j,4) for j in (0,1)]
        gold = [case[0]%4 for case in cases]
        labels = np.array(fit['targets'][str(seed)])
        for i,(j,n) in enumerate(((0,4),(1,12),(0,12))):
            _,x,l,r,_,y = cases[j]
            f,o = infer(np.array(fit['theta']),x[:,:n],l[:,:n],r[:,:n],y[:,:n])
            for probs,selected in [(f,labels[i,:,:4]),(o,labels[i,:,4:])]:
                value = np.take_along_axis(probs,selected[:,:,None],axis=2)[:,:,0]
                assert np.max(probs.max(2)-value)<1.e-9
        rng = np.random.default_rng(25100000+seed)
        order = np.array([rng.permutation(16) for _ in range(16)])
        final = np.concatenate((labels[2],labels[1]),1)
        events = [(order[:,j%16],v) for j,v in enumerate(np.hstack(labels).T)]
        events.extend((order[:,j],np.full(16,4)) for j in [0,3,10,13])
        events.extend((order[:,j],final[:,j]) for j in [13,10,3,0])
        assert len(events)==32
        totals = {}
        for method in ('joint','scale','axis','plain','random','shallow','shift'):
            trace = replay(logs['variants']['joint' if method=='shift' else method],events)
            for stage,(v,y) in enumerate(trace):
                if method=='shift':
                    v = v[np.arange(16)-1]
                good = (v==y)
                row = dict(ok=int(good[y!=4].sum()),miss=count(v[y!=4]==4,False),
                    extra=count(v[:,:16][y[:,:16]==4],4),fit=count(v[:,16:],4),
                    exact=int(np.logical_and.reduce(good,axis=1).sum()))
                if stage==3:
                    row['deleted'] = int((v[:,:16][y[:,:16]==4]==4).sum())
                expected[f'{seed}/{method}/stage{stage}'] = row
            restored = v[np.arange(16)[:,None],order]
            assert np.array_equal(y[np.arange(16)[:,None],order],final)
            for j,table in enumerate(np.split(restored,2,axis=1)):
                solve = exam(seed,j)
                result = solve(table)
                truth = solve(gold[j])
                direct = solve(labels[2-j])
                match = result==truth
                expected[f'{seed}/{method}/tree{j}'] = dict(full=same(table,gold[j]),
                    correct=int(match.sum()),pairs=int((match[:,:32]&match[:,32:]).sum()),
                    abstain=count(result==4,False),direct=int((direct==truth).sum()),
                    directfull=same(labels[2-j],gold[j]))
            sub = [v for k,v in expected.items() if k.startswith(f'{seed}/{method}/')]
            totals[method] = {key:sum(r.get(key,0) for r in sub) for key in set().union(*sub)}
        groups[str(seed)] = totals
        z = totals['joint']
        low = totals['shallow']
        checks[str(seed)] = dict(retain=z['ok']==68*16,empty=not z['extra']+z['fit'],
            recall=z['full']>29 and z['correct']==z['direct'],
            benefit=all(z['ok']>totals[k]['ok'] for k in ['shift','random','plain']),
            depth=low['ok']<=z['ok'] and low['extra']+low['fit']>=z['extra']+z['fit'])
    assert read(root/'decisions.json.gz')==expected
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(all(v.values()) for v in checks.values()))
    print('Verified independent teaching, query-space replay, selective deletion and tree answers.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
