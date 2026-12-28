"""Record all schedules before paired scoring."""
from pathlib import Path
import sys
from train import read,save,world,frozen,run_schedule,fingerprint


def run(dest,seed,cfg):
    params,cal=frozen(seed)
    records={}
    for k,base in zip(cfg['widths'],cfg['seeds']):
        for j in range(cfg['count']):
            data=world(base+j,k)
            records[f'{k}/{j}']={pick:run_schedule(params,cal,k,data,pick) for pick in ('G','F','O')}
    save(dest,seed+'.json.gz',dict(model=fingerprint(cal),records=records))
    print('Sealed paired worlds',seed,len(records))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,config_path=sys.argv[1:]
    run(Path(dest),seed,read(Path(config_path)))
