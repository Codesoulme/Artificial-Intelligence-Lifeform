"""Independently rebuild teaching labels and queries. Recount native raw score choices."""
from pathlib import Path
import sys
import numpy as np
from train import ROOT,read
from learnupdate_1395.audit import data,infer
from cycle_1268.stream import layout


def exam(seed,side):
    rng = np.random.default_rng(21050000+seed+side*100)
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


def choose(raw):
    assert np.isfinite(raw['scores']).all() and np.isfinite(raw['gap'])
    selected = [[max(range(4),key=lambda k:row[k]) for row in world] for world in raw['scores']]
    assert np.shape(selected)==np.shape(raw['reversed'])==(16,24)
    return np.array(selected)


def audit(root):
    fit = read(root/'fit.json')
    assert fit['theta']==read(ROOT.parent/'answerstop_1398/results/fit.json')['theta']
    expected,groups,checks = {},{},{}
    for seed in (282000,283000):
        logs = read(root/f'{seed}.json.gz')
        assert logs['seed']==seed and logs['refs'][:16]==layout(0)+layout(1)
        assert len(set(map(tuple,logs['refs'])))==24
        init = choose(logs['initial'])
        cases = [data(21000000+seed+100*j,4) for j in (0,1)]
        gold = [case[0]%4 for case in cases]
        labels = np.array(fit['targets'][str(seed)])
        for i,(j,n) in enumerate(((0,4),(1,12),(0,12))):
            _,x,l,r,_,y = cases[j]
            f,o = infer(np.array(fit['theta']),x[:,:n],l[:,:n],r[:,:n],y[:,:n])
            for scores,selected in [(f,labels[i,:,:4]),(o,labels[i,:,4:])]:
                value = np.take_along_axis(scores,selected[:,:,None],axis=2)[:,:,0]
                assert np.max(scores.max(2)-value)<1.e-9
        totals = {}
        for method in ('joint','early','late'):
            for case in logs['stats']['gradient']:
                assert abs(case['analytic']-case['estimate'])<=.01*abs(case['analytic'])
            run = logs['results'][method]
            assert len(run['history'])==3
            key = f'{seed}/{method}/'
            last = logs['initial']
            for step,row in enumerate(run['history']):
                assert row['before']==last['stamp']
                target = step%2
                old = choose(last).reshape(16,3,8)
                result = choose(row).reshape(16,3,8)
                assert len(row['relative'])==len(row['residual'])==16
                assert np.isfinite(row['relative']+row['residual']).all()
                assert np.allclose(np.sqrt(np.square(row['early'])+np.square(row['late'])),row['relative'],rtol=1.e-10)
                if method!='joint':
                    assert max(row['early' if method=='late' else 'late'])==0
                assert min(row['chosen'])>=0 and max(row['chosen'])<=24
                missed = count(result[:,target],labels[step])
                if step==1:
                    missed += count(result[:,0],labels[0])
                if step==2:
                    missed += count(result[:,1],labels[1])
                expected[key+f'write{step}'] = dict(written=count(result[:,target],labels[step]),
                    upstream=count(labels[step],gold[target]),accumulated=missed,
                    neighbor=count(result[:,1-target],old[:,1-target]),checks=count(result[:,2],old[:,2]),
                    reverse=count(result.reshape(16,24),row['reversed']),
                    relative=max(row['relative']),residual=max(row['residual']))
                last = row
            erased = choose(run['erased'])
            expected[key+'reset'] = dict(erased=count(erased,init),
                reverse=count(erased,run['erased']['reversed'])+count(init,logs['initial']['reversed']))
            for side in (0,1):
                solve = exam(seed,side)
                student = result[:,side]
                oracle = gold[side]
                direct = labels[2-side]
                values,truth,control = solve(student),solve(oracle),solve(direct)
                assert values.tolist()==run['answers'][side]
                hits = values==truth
                expected[key+f'test{side}'] = dict(native=same(student,oracle),direct=same(direct,oracle),
                    same=same(student,direct),answers=int(hits.sum()),
                    pairs=int(np.sum(hits[:,:32]&hits[:,32:])),disagreement=count(values,control),
                    direct_answers=1024-count(control,truth),
                    blank=1024-count(solve(init.reshape(16,3,8)[:,side]),truth))
            subset = [r for path,r in expected.items() if path.startswith(key)]
            totals[method] = {field:(max if field in ['relative','residual'] else sum)(
                row[field] for row in subset if field in row) for field in set().union(*subset)}
        groups[str(seed)] = totals
        z = totals['joint']
        checks[str(seed)] = dict(writes=not (z['written'] or z['accumulated']),intact=not sum(z[k] for k in ('neighbor','checks','reverse','erased')),
            cost=z['relative']<=1.000001,matched=all(t['residual']<.001 for t in totals.values()),transfer=not z['disagreement'] and z['native']>29,
            advantage=all(totals[which]['accumulated']>z['accumulated'] for which in ('early','late')))
    assert read(root/'decisions.json.gz')==expected
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(all(v.values()) for v in checks.values()))
    print('Verified learned lessons, answer scores, return checks and new trees.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
