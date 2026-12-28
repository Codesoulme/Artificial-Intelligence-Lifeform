"""Generate deterministic episodes. Learner observes only the current target and timely feedback."""
from pathlib import Path
import random
import gzip
import json
import sys
import time
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from align_1298.train import SEEDS,read,save as default_save,digest,PERMS,load,transform

MAIN='robust'
METHODS=(MAIN,'strict','first','none','local','frozen')
FAULTS=((),(1,),(2,),(3,),(1,2))


def save(root,name,obj):
    if not name.endswith('.gz'):
        return default_save(root,name,obj)
    root.mkdir(exist_ok=True)
    data=json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    with (root/name).open('xb') as out:
        out.write(gzip.compress(data,compresslevel=4,mtime=0))


def train():
    rng=random.Random(1299)
    streams=[]
    for p in PERMS:
        seq=[]
        for _ in range(5):
            block=[0,1,3,5,15]
            rng.shuffle(block)
            seq.extend(block)
        streams.append(dict(source=seq,target=[transform(x,p) for x in seq]))
    return dict(vocab=[1,3,5,15],streams=streams)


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
