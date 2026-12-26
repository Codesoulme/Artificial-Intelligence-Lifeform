"""Audit published T1200 scores. This script never imports the model."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
from measure import score, read

HERE = Path(__file__).resolve().parent
STORE = HERE/'results'


def independent(root, reports):
    # Axis order: support question, receipt, read query, class.
    for key, report in reports.items():
        batch, training, cue = key.split('-')
        cases = []
        for start in (0,8):
            record = read(root/f'{batch}-{training}-96-{cue}-{start}'/'trace.json.gz')
            cases.extend(record['samples'])
        base = np.array([c['baseline'] for c in cases])
        raw = np.array([[b['scores'] for b in c['branches']] for c in cases])
        assert base.shape == (16,32,4) and raw.shape == (16,4,32,4)
        assert np.isfinite(raw).all() and np.isfinite(base).all()
        pred = raw.argmax(-1)
        orig = base.argmax(-1)[:,None,:]
        y = np.arange(4)[None,:,None]
        old = np.arange(16)%4
        assert int(((orig[:,:,16:] == old) & (pred[:,:,16:] != old)).sum()) == report['stats']['damaged']
        equal = np.eye(16,dtype=bool)
        masks = {'same':equal}
        if cue != '33':
            values = np.indices((4,4))[int(cue)-34].ravel()
            matches = values[:,None] == values[None,:]
            masks['transfer'] = matches & ~equal
            assert int(((pred[:,:,:16]==y) & ~matches[:,None]).sum()) == report['otherRepeats']
        for field, mask in masks.items():
            chosen = mask[:,None,:]
            correct = pred[:,:,:16] == y
            initial = orig[:,:,:16] == y
            r = report[field]
            assert (correct & chosen).sum() == r['correct']
            assert (correct & ~initial & chosen).sum() == r['fixed']
            assert (~correct & initial & chosen).sum() == r['broken']
            assert sum(((np.roll(pred[:,:,:16],k,axis=1)==y)&chosen).sum() for k in (1,2,3)) == r['mismatched']
            probability = np.exp(raw-raw.max(axis=-1,keepdims=True))
            probability /= probability.sum(-1,keepdims=True)
            def for_receipt(k):
                return np.stack([probability[:,(v+k)%4,:16,v][mask] for v in range(4)])
            diff = for_receipt(0).mean()-np.mean([for_receipt(k) for k in (1,2,3)])
            assert abs(diff-r['meanProbabilityVsMismatch']) < 1e-12
        assert Counter(str(len(set(pred[i,:,i]))) for i in range(16)) == report['answerDiversity']


def verify(root):
    for rel, expected in read(STORE/'sources.json').items():
        path = HERE.parents[1]/rel
        if not path.is_file() and rel.startswith('core/'):
            path = HERE.parents[1]/'github_core'/rel
        assert sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest() == expected, rel
    reports = score(root)
    assert reports == read(STORE/'score.json')
    independent(root,reports)
    for rel, expected in read(STORE/'traces.json').items():
        assert sha256((root/rel).read_bytes()).hexdigest() == expected, rel
    print('Verified sources, traces, recomputed scores and independent counts.')
    for key, r in reports.items():
        print(key, 'same', r['same']['correct'], '/ 64', 'transfer',
              str(r['transfer']['correct'])+' / 192' if 'transfer' in r else 'unknown',
              'damaged', r['stats']['damaged'], 'passed', r['passed'])


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path, nargs='?', default=STORE)
    verify(cli.parse_args().root)
