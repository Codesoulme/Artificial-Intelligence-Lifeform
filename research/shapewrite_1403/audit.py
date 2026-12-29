"""Independently rebuild teaching labels and queries. Recount native raw score choices."""
from pathlib import Path
import sys
import numpy as np
from train import ROOT,read
from learnupdate_1395.audit import data,infer
from cycle_1268.stream import layout


def exam(seed,side):
    rng = np.random.default_rng(23050000+seed+side*100)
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
        physical = table.copy()
        physical[:,4:] += 4
        states = np.take_along_axis(both,physical[:,None,:],2)
        values = np.take_along_axis(states,leaves,2)
        bits = np.take_along_axis(states,ops,2)
        for width in (64,32,16,8,4,2,1):
            values = np.where(bits[:,:,width-1:2*width-1],values[:,:,1::2],values[:,:,::2])
        return values
    return lambda table:solve(table)[:,:,0]


def count(a,b):
    return int(np.count_nonzero(np.asarray(a)!=b))


def same(a,b):
    return int(np.sum(np.all(a==b,axis=1)))


def decode_scores(start,end,amplitude):
    a,b = np.asarray(start),np.asarray(end)
    assert a.shape==b.shape==(16,32,4)
    base = np.argmax(a,axis=-1)
    delta = b-a
    values = (delta-delta.sum(2,keepdims=True)/4)/amplitude
    templates = np.eye(4)-.25
    residual = abs(values[:,:,None,:]-templates).max(3)
    winner = residual.argmin(2)
    found = (residual<=.1).any(2)
    result = np.where(found,winner,base)
    largest = np.where((a==b).all(2),base,delta.argmax(2))
    return dict(shape=result,native=b.argmax(2),shift=result[np.arange(16)-1],delta=largest),found


def audit(root):
    fit = read(root/'fit.json')
    assert fit['theta']==read(ROOT.parent/'answerstop_1398/results/fit.json')['theta']
    expected,groups,checks = {},{},{}
    for seed in (282000,283000):
        logs = read(root/f'{seed}.json.gz')
        assert logs['seed']==seed and logs['refs'][:16]==layout(0)+layout(1)
        assert len(set(map(tuple,logs['refs'])))==32 and len(logs['history'])==3
        held = [[a,b,c] for a in range(16,20) for b in range(24,28) for c in (34,35)
                if [a,b,c] not in logs['refs'][:24]]
        assert held[:8]==logs['refs'][24:]
        stats = logs['stats']
        amplitude = min(.01,.8*stats['size']/stats['bound'])
        assert amplitude==stats['amplitude'] and amplitude>0
        origin = logs['initial']
        blank = np.array(origin['scores']).argmax(2)
        cases = [data(23000000+seed+100*j,4) for j in (0,1)]
        gold = [case[0]%4 for case in cases]
        labels = np.array(fit['targets'][str(seed)])
        for i,(j,n) in enumerate(((0,4),(1,12),(0,12))):
            _,x,l,r,_,y = cases[j]
            f,o = infer(np.array(fit['theta']),x[:,:n],l[:,:n],r[:,:n],y[:,:n])
            for scores,selected in [(f,labels[i,:,:4]),(o,labels[i,:,4:])]:
                value = np.take_along_axis(scores,selected[:,:,None],axis=2)[:,:,0]
                assert np.max(scores.max(2)-value)<1.e-9
        lessons = [labels[0],np.c_[labels[0],labels[1]],np.c_[labels[2],labels[1]]]
        for step,lesson in enumerate(lessons):
            rec = logs['history'][step]
            n = lesson.shape[1]
            results,found = decode_scores(origin['scores'],rec['scores'],amplitude)
            reverse,other = decode_scores(origin['reverse'],rec['reverse'],amplitude)
            assert found.tolist()==rec['readout']['present']
            assert np.isfinite(rec['relative']).all() and len(rec['relative'])==16
            for mode,table in results.items():
                assert table.tolist()==rec['readout'][mode]
                row = dict(ok=lesson.size-count(table[:,:n],lesson),blank=count(blank[:,n:24],table[:,n:24]),
                    outside=count(blank[:,24:],table[:,24:]),reverse=count(table,reverse[mode]))
                if mode=='shape':
                    row.update(seen=count(found[:,:n],False),empty=count(found[:,n:24],False),
                        extra=count(found[:,24:],False),unstable=count(found,other))
                expected[f'{seed}/{mode}/stage{step}'] = row
        reset,a = decode_scores(origin['scores'],logs['erased']['scores'],amplitude)
        _,b = decode_scores(origin['reverse'],logs['erased']['reverse'],amplitude)
        expected[f'{seed}/shape/clear'] = dict(erased=int(a.sum()+b.sum()),reset=count(blank,reset['shape']),
            peak=max(value for r in logs['history'] for value in r['relative']))
        totals = {}
        for mode,table in results.items():
            for j in (0,1):
                solve = exam(seed,j)
                current = table[:,j*8:j*8+8]
                pred = solve(current)
                truth = solve(gold[j])
                direct = solve(labels[2-j])
                assert pred.tolist()==logs['answers'][mode][j]
                hit = pred==truth
                expected[f'{seed}/{mode}/test{j}'] = dict(full=same(current,gold[j]),correct=1024-count(pred,truth),
                    pairs=int((hit[:,:32]&hit[:,32:]).sum()),changed=count(pred,direct),direct=1024-count(direct,truth))
            sub = [v for k,v in expected.items() if k.startswith(f'{seed}/{mode}/')]
            totals[mode] = {key:sum(r.get(key,0) for r in sub) for key in set().union(*sub)}
        groups[str(seed)] = totals
        z = totals['shape']
        checks[str(seed)] = dict(recall=z['seen']+z['ok']==1280,scope=not z['empty']+z['extra'],
            stable=not sum(z[k] for k in ('reverse','unstable','erased','reset')),budget=z['peak']<=.800001,
            transfer=z['full']>29 and z['changed']==0,
            advantage=all(z['full']>totals[n]['full'] for n in ('native','shift')))
    assert read(root/'decisions.json.gz')==expected
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(all(v.values()) for v in checks.values()))
    print('Verified raw responses, signal templates, scope checks and held-out queries.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
