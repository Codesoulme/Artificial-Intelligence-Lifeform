"""Reconstruct all eight offers for each of the 96 continuation steps."""
from pathlib import Path
import hashlib
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT))
from trajectory_1442.prefix import SEEDS as DEV, save
from retest_1440.study import SEEDS as HIST, process, ask, read, encode, questions96, candidates
from prefix_1432.study import send
from stateonly_1420.train import labels


def origin(seed):
    assert seed in HIST+DEV
    prefix = 'retest_1440' if seed in HIST else 'trajectory_1442'
    doc = read(ROOT/prefix/'results'/f'{seed}.json.gz')
    assert doc['seed']==seed and doc['peak_error']<1.e-9
    return doc,read(ROOT/'stateonly_1420/results/fit.json')['models'][doc['weights']]


def build(seed):
    _,model = origin(seed)
    names = labels(seed+500000)
    extra = seed+3210000
    roles = candidates(extra)[0][:96]
    cols,hashes = [],[]
    with process(HERE/'parser.py') as parser:
        send(parser,model)
        for k in range(8):
            raw = questions96(extra+14460000+100003*k,roles[:,k],names,'extra')
            hashes.append(hashlib.sha256(encode(raw)).hexdigest())
            parsed = ask(parser,raw)
            assert len(parsed)==96*16
            for n,sel in enumerate(parsed):
                t,i = divmod(n,16)
                assert sel==[names[i][h][v] for h,v in zip((0,1,2,2),roles[t,k,i],strict=True)]
            cols.append(parsed)
        parser.stdin.close()
        assert parser.wait(timeout=10)==0
    chosen = np.asarray(cols).reshape(8,96,16,4).transpose(1,0,2,3)
    return dict(seed=seed,hashes=hashes,parsed=chosen.tolist())


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    seed = int(sys.argv[1])
    save(Path(sys.argv[2]),f'parsed-{seed}.json.gz',build(seed))
