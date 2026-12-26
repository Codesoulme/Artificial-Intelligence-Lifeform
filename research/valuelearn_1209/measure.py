"""Schedule the same independent test batches as four shorter jobs."""
import argparse
from pathlib import Path
import sys
from learn import SEEDS, METHODS, stop, restore as load, fingerprint, prior
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pairing_1202'))
from test_pairs import part


def piece(out,folder,seed,method,cue,start):
    stop()
    (p,m,v),meta=load(folder,seed,method,96)
    del m,v
    for a in p.values():a.flags.writeable=False
    batches=[];times=[]
    for first in (start,start+2):
        record,elapsed=part(p,cue,first)
        batches.append(record);times.append(elapsed)
    assert fingerprint(p)==meta['finish'][0]
    out.mkdir(parents=True,exist_ok=False)
    prior.dump(out/'trace.json.gz',dict(seed=seed,method=method,cue=cue,shared=meta['finish'][0],batches=batches))
    prior.dump(out/'time.json',times)
    print(seed,method,cue,start,'16 branches',flush=True)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('out',type=Path)
    cli.add_argument('folder',type=Path)
    cli.add_argument('seed',type=int,choices=SEEDS)
    cli.add_argument('method',choices=METHODS)
    cli.add_argument('cue',type=int,choices=(34,35))
    cli.add_argument('start',type=int,choices=(0,4,8,12))
    piece(**vars(cli.parse_args()))
