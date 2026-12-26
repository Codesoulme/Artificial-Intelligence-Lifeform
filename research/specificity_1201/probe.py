"""T1201: finite, read-only contrasts on T1200. No model imports."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent/'feedback_1200/results'
EPS = 1e-12


def guard():
    for folder in (HERE, HERE.parent, HERE.parents[1], SOURCE, SOURCE.parent):
        if (folder/'STOP').exists() or (folder/'evidence/STOP').exists():
            raise SystemExit('STOP')


def load(root, key):
    prefix, cue = key.rsplit('-', 1)
    hashes = json.loads((root/'traces.json').read_bytes())
    cases = []
    for start in (0, 8):
        path = f'{prefix}-96-{cue}-{start}/trace.json.gz'
        raw = (root/path).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == hashes[path]
        record = json.loads(gzip.decompress(raw))
        assert (record['key'],record['cue'],record['start']) == (prefix+'-96',int(cue),start)
        assert record['questions'] == [[16+i,24+j,k] for k in (int(cue),32) for i in range(4) for j in range(4)]
        cases.extend(record['samples'])
    assert [c['index'] for c in cases] == list(range(16))
    assert all(c['baseline'] == cases[0]['baseline'] and [v['receipt'] for v in c['branches']] == list(range(4)) for c in cases)
    base = np.asarray(cases[0]['baseline'], dtype=np.float64)
    after = np.asarray([[v['scores'] for v in c['branches']] for c in cases], dtype=np.float64)
    assert base.shape == (32,4) and after.shape == (16,4,32,4)
    assert np.isfinite(base).all() and np.isfinite(after).all()
    return base, after


def decompose(base, after):
    # No attribute map, matching masks, probe labels, or class selection here.
    delta = after - base
    delta -= delta.mean(axis=-1, keepdims=True)
    common = delta.mean(axis=0, keepdims=True)
    residual = delta - common
    energy = float(np.sum(delta**2))
    remaining = float(np.sum(residual**2))
    assert np.isclose(energy, remaining+16*np.sum(common**2), atol=EPS, rtol=1e-12)
    return after-common, residual, remaining/energy if energy else None


def interaction(change):
    # Order is teaching input, receipt, probe, class. Center over classes,
    # then over receipts. Each contrast is one value minus the other three's mean.
    rel = (change-change.mean(axis=3,keepdims=True))*(4/3)
    relative = (rel-rel.mean(axis=1,keepdims=True))*(4/3)
    matrix = np.einsum('iyjy->iyj',relative)
    centered = matrix - matrix.mean(0,keepdims=True) - matrix.mean(2,keepdims=True) + matrix.mean((0,2),keepdims=True)
    assert np.max(np.abs(centered.mean(0))) < EPS and np.max(np.abs(centered.mean(2))) < EPS
    return centered


def masks(axis):
    coords = np.indices((4,4)).reshape(2,-1)
    equal = coords[:,:,None] == coords[:,None,:]
    return equal[axis] & ~equal[1-axis], equal[1-axis] & ~equal[axis], ~equal[axis]


def pairs(matrix, axis):
    pos, neg, _ = masks(axis)
    def ordered(mask):
        return np.stack([matrix[mask[:,j],:,j].T for j in range(16)],axis=1)
    a,b = ordered(pos), ordered(neg)
    assert a.shape == b.shape == (4,16,3)
    gap = a.mean(-1) - b.mean(-1)
    d = a[:,:,:,None]-b[:,:,None,:]
    wins = (d>EPS).sum((2,3))
    ties = (np.abs(d)<=EPS).sum((2,3))
    return dict(mean=float(gap.mean()), positive=int((gap>EPS).sum()),
                byReceipt=gap.mean(1).tolist(), wins=int(wins.sum()), ties=int(ties.sum()),
                rate=float((wins+0.5*ties).mean()/9), gaps=gap.tolist(),
                perProbeWins=wins.tolist(), perProbeTies=ties.tolist())


def decisions(scores, base, axis, fractional=False):
    if fractional:
        maxima = np.abs(scores-scores.max(-1,keepdims=True))<=EPS
        votes = maxima / maxima.sum(-1,keepdims=True)
        hits = np.einsum('iyjy->iyj',votes[:,:,:16,:])
    else:
        answers = scores.argmax(-1)
        hits = answers[:,:,:16] == np.arange(4)[None,:,None]
    result = {'same':float(np.einsum('iyi->iy',hits).sum())}
    if axis is not None:
        related,_,other = masks(axis)
        new, repeat = [float(hits.transpose(0,2,1)[m].sum()) for m in (related,other)]
        result.update(new=new, repeat=repeat, selectivity=new/192-repeat/768)
    if not fractional:
        old = np.arange(16)%4
        result['damage'] = int(((base[16:].argmax(-1)==old) & (answers[:,:,16:]!=old)).sum())
    return result


def analyze(base, after, cue):
    adjusted,residual,share = decompose(base,after)
    axis = None if cue==33 else cue-34
    matrix = interaction((after-base)[:,:,:16])
    assert np.allclose(matrix,interaction(residual[:,:,:16]),rtol=0,atol=EPS)
    return dict(residualShare=share, raw=decisions(after,base,axis), adjusted=decisions(adjusted,base,axis),
                residual=decisions(residual,base,axis,True), pairs=pairs(matrix,axis or 0),
                common=(after-adjusted)[0].tolist(), matrix=matrix.tolist(),
                adjustedAnswers=adjusted.argmax(-1).tolist())


def score(root):
    result = {}
    for b in (0,1):
        for train in ('single','multi'):
            for cue in (33,34,35):
                guard()
                key = f'b{b}-{train}-{cue}'
                result[key] = analyze(*load(root,key),cue)
        for cue in (34,35):
            r = result[f'b{b}-multi-{cue}']
            m = r['pairs']
            hidden = result[f'b{b}-multi-33']['pairs']['mean']*(1 if cue==34 else -1)
            single = result[f'b{b}-single-{cue}']['pairs']['rate']
            r['checks'] = dict(strength=m['mean']>=.0001, direction=m['positive']>=40,
                               receipts=sum(v>EPS for v in m['byReceipt'])>=3, ranking=m['rate']>=.6,
                               vsSingle=m['rate']-single>=.05, vsHidden=m['mean']>hidden)
            r['passed'] = all(r['checks'].values())
    return result


def tests():
    i,y,j,k = np.indices((16,4,16,4))
    zero = np.zeros((16,4))
    bias = (y==k)*(i+3*j) + (i*j*k) + 7*i*y*j
    assert np.max(np.abs(interaction(bias))) < EPS
    assert pairs(interaction(bias),0)['ties']==576
    assert decisions(np.zeros((16,4,32,4)),np.zeros((32,4)),0,True)['same']==16
    for axis in (0,1):
        same = (i//4==j//4) if axis==0 else (i%4==j%4)
        effect = (same & (y==k)).astype(float)
        for sign in (1,-1):
            mat = interaction(sign*effect+bias)
            out = pairs(mat,axis)
            assert out['rate']==(sign+1)/2 and pairs(mat,1-axis)['rate']==(1-sign)/2
            assert abs(out['mean']-sign*4/3)<EPS
        adj, res, share = decompose(zero,effect)
        assert abs(share-.75)<EPS and np.allclose(adj.argmax(-1),res.argmax(-1))
    assert decompose(zero, np.ones_like(bias,dtype=float))[2] is None
    assert decompose(zero,(y==k).astype(float))[2]<EPS


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--source',type=Path,default=SOURCE)
    cli.add_argument('--out',type=Path)
    cli.add_argument('--test',action='store_true')
    args = cli.parse_args()
    tests()
    if args.test:
        print('Synthetic contrasts passed')
    else:
        data = score(args.source)
        if args.out:
            args.out.mkdir(parents=True,exist_ok=False)
            raw=(json.dumps(data,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
            (args.out/'cases.json.gz').write_bytes(gzip.compress(raw,mtime=0))
        else:
            for k,r in data.items():
                p = r['pairs']
                print(k,'difference %.8f'%p['mean'],'wins %.3f'%p['rate'],'positive',p['positive'],'pass',r.get('passed','control'))
