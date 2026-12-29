"""Build all held-out prefixes before judging when the model should have stopped."""
from pathlib import Path
import sys
from train import read,save,scenario,stop,CASES


def run(dest,seed,fit):
    panels = []
    for batch in range(8):
        key = 20000000+seed+100*batch
        out = {}
        for case in CASES:
            log,_ = scenario(key,fit['theta'],case=='late')
            for row in log:
                row['accept'] = stop(row,fit)
            out[case] = log
        panels.append(out)
    save(dest,str(seed)+'.json.gz',dict(seed=seed,results=panels))
    print('Scored decision points',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    destination, _, _, number, _, config = sys.argv[1:]
    run(Path(destination),int(number),read(Path(config)))
