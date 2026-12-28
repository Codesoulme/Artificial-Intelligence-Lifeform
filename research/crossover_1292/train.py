"""Fix texts and order without attaching either individual's answers."""
from pathlib import Path
from itertools import product
import sys
import time
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from causal_1291.train import SEEDS,read,save,digest

MAIN='live'
BITS=tuple(product((0,1),repeat=2))
CELLS=tuple((start,lesson) for start in BITS for lesson in BITS)
METHODS=(MAIN,'table','initial','flipA','flipB','frozen')


def train():
    root=ROOT.parent/'causal_1291/results'
    assert digest(root/'fit.json')==read(root/'records.json')['fit.json']
    source=read(root/'fit.json')
    out={}
    for seed in map(str,SEEDS):
        case=source[seed]
        def clean(r):
            return {k:r[k] for k in ('text','span','stem','options')}
        asked=[clean(case['rows'][case['order'].index(i)]) for i in (1,11)]
        rows=[clean(r) for r in case['rows'][14:]]
        assert len(rows)==32 and len(set(r['span'] for r in asked+rows))==34
        out[seed]=dict(asked=asked,rows=rows+asked)
    return out


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    before=time.perf_counter_ns()
    result=train()
    duration=time.perf_counter_ns()-before
    if len(sys.argv)==1:
        assert result==read(ROOT/'results/fit.json')
    else:
        save(Path(sys.argv[1]),'fit.json',result)
        save(Path(sys.argv[1]),'fit-time.json',dict(ns=duration))
    print('Locked write decisions',len(result))
