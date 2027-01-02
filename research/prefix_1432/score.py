"""Independently count correct pairs and their overlap from addresses alone."""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from stateonly_1420.train import read,labels

SEEDS = (631024,632051,633078,634105)
PAIRS = np.array(list(itertools.permutations(range(4),2)))


def targets(seed):
    by_room = []
    for j in range(4):
        rng = np.random.default_rng(36830000+seed+100*j)
        by_room.append(np.array([rng.permutation(4) for _ in range(32)]).reshape(2,16,4).transpose(1,0,2))
    return np.stack(by_room,1)


def canonical(state,code,bank):
    raw = (np.array(bank)@np.array(state['matrix'])).reshape(16,4,2,4,4)
    ordered = np.empty_like(raw)
    for i,(rooms,lights,pans) in enumerate(state['names']):
        for a,name in enumerate(code[i][0][:4]):
            row = raw[i,rooms.index(name)]
            for kind,keys in enumerate((pans,lights)):
                for j,key in enumerate(code[i][2-kind][:4]):
                    ordered[i,a,kind,j] = row[kind,keys.index(key)]
    return ordered


def masks(addresses,truth):
    good = addresses==truth
    pans,lights = good[:,:,0],good[:,:,1]
    pair = pans[:,:,PAIRS].all(-1)
    return good,lights[:,:,:,None]&pair[:,:,None,:]


def summarize(directory):
    worlds = {}
    totals = {}
    differences = []
    advantage,lossless = [],[]
    fit = read(ROOT/'stateonly_1420/results/fit.json')
    for seed in SEEDS:
        doc = read(directory/f'{seed}.json.gz')
        assert doc['seed']==seed and doc['peak_error']<1.e-9
        assert doc['weights']==str(282000+1000*(SEEDS.index(seed)%2))
        bank = fit['models'][doc['weights']]['bank']
        code = labels(seed+500000)
        truth = targets(seed)
        noise = np.asarray(doc['noise']).reshape(3,96,3,16)
        assert not noise[:,:,0].any()
        for section in noise:
            for i in range(16):
                iid,block = section[:,1,i],section[:,2,i]
                assert np.array_equal(iid[iid!=0],block[block!=0])
                positions = np.flatnonzero(block)
                assert not positions.size or positions[-1]-positions[0]+1==positions.size
        stats = doc['scores']
        worlds[str(seed)] = dict(scores=stats,errors=(noise[:,:,1]!=0).sum((1,2)).tolist())
        for j,arm in enumerate(doc['arms']):
            previous = None
            for t,row in enumerate(stats[arm]):
                state = doc['record']['snapshots'][t][j]
                good,ok = masks(canonical(state,code,bank).argmax(-1),truth)
                assert row['round']==96*(t+1) and row['pairs']==ok.sum()
                assert row['lanes']==ok.sum((1,2,3)).tolist()
                assert row['full']==good.all((2,3)).sum() and row['bad']==(~good).sum()
                if previous is not None:
                    assert row['lost']==(previous&~ok).sum()
                    assert row['gained']==(ok&~previous).sum()
                previous = ok
                aggregate = totals.setdefault(arm,[{}, {}, {}])[t]
                for k in ('pairs','bad','full','gained','lost'):
                    if k in row:
                        aggregate[k] = aggregate.get(k,0)+row[k]
        for kind in ('clean','iid','block'):
            a,b = stats['entropy_'+kind],stats['novel_'+kind]
            advantage.append(a[0]['pairs']>b[0]['pairs'])
            if kind!='clean':
                lossless.append(a[2]['pairs']>=a[1]['pairs'] and a[2]['lost']==0)
        differences.append(stats['entropy_block'][2]['pairs']-stats['entropy_iid'][2]['pairs'])
    return dict(worlds=worlds,totals=totals,block_minus_iid=differences,
        prefer_entropy=all(advantage),lossless_extension=all(lossless),
        same_direction=min(differences)>0 or max(differences)<0)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    print(json.dumps(summarize(Path(sys.argv[1])),sort_keys=True,indent=2))
