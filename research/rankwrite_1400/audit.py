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


def bounds(stats,entry,method,side,targets,step):
    h = np.array(stats['row_gram'])
    mat = np.array(stats['column_gram'])
    raw = np.array(stats['raw'])
    ids = range(side*8,side*8+8) if method=='free' else range(24)
    floor,needed,singles,loops = [],[],[],[]
    assert len(entry['certificates'])==16
    for row,cert in zip(targets,entry['certificates'],strict=True):
        positions = []
        directions = []
        for pos in ids:
            for offset in (1,2,3):
                vec = np.zeros(4)
                vec[row[pos]] = 1
                vec[(row[pos]+offset)%4] = -1
                positions.append(pos)
                directions.append(vec)
        d = np.array(directions)
        gram = h[np.ix_(positions,positions)]*(d@mat@d.T)
        rhs = -(raw[positions]*d).sum(1)
        single = max(0.,float(np.max(rhs/np.sqrt(np.diag(gram)))))/stats['base_norm']
        assert np.isclose(single,cert['single'],rtol=1.e-7,atol=1.e-8)
        singles.append(cert['single'])
        for label,gap,log in [('zero',0.,floor),('margin',.05,needed)]:
            data = cert[label]
            weights = np.array(data['weights'])
            assert np.isfinite(weights).all() and min(weights)>=0 and len(weights)==len(rhs)
            numerator = sum(weights*(rhs+gap))
            square = float(weights@gram@weights)
            if weights.any():
                assert square>0
                witness = numerator/np.sqrt(square)/stats['base_norm']
            else:
                witness = 0.
            assert np.isclose(witness,data['bound'],rtol=1.e-6,atol=1.e-7)
            log.append(data['bound'])
            loops.append(data['steps'])
    n = sum(v>1.001 for v in floor)
    return dict(single=sum(v>1.001 for v in singles),excluded=n,final_excluded=n if step==2 else 0,
        peak=max(floor),margin=max(needed),cycles=max(loops))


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
        for method in ('bounded','margin','free'):
            run = logs['results'][method]
            assert len(run['history'])==3
            key = f'{seed}/{method}/'
            last = logs['initial']
            replay = init.copy()
            for step,row in enumerate(run['history']):
                assert row['before']==last['stamp']
                target = step%2
                old = choose(last).reshape(16,3,8)
                result = choose(row).reshape(16,3,8)
                assert len(row['relative'])==len(row['residual'])==16
                assert np.isfinite(row['relative']+row['residual']).all()
                missed = count(result[:,target],labels[step])
                if step==1:
                    missed += count(result[:,0],labels[0])
                if step==2:
                    missed += count(result[:,1],labels[1])
                replay[:,target*8:target*8+8] = labels[step]
                info = bounds(logs['stats'],row,method,target,replay,step)
                expected[key+f'write{step}'] = dict(**info,written=count(result[:,target],labels[step]),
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
            totals[method] = {field:(max if field in ['relative','residual','peak','margin','cycles'] else sum)(
                row[field] for row in subset if field in row) for field in set().union(*subset)}
        groups[str(seed)] = totals
        z = totals['bounded']
        checks[str(seed)] = dict(writes=not (z['written'] or z['accumulated']),intact=not sum(z[k] for k in ('neighbor','checks','reverse','erased')),
            cost=z['relative']<=1.000001,transfer=not z['disagreement'] and z['native']>29)
    assert read(root/'decisions.json.gz')==expected
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(all(v.values()) for v in checks.values()))
    print('Checked inner product bounds, learned lessons, answer scores, return checks and new trees.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
