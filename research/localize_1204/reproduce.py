"""Reconstruct T1204 from a T1203b reproduction directory."""
import argparse
from itertools import product
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent


def jobs(weights,out):
    for seed,m,cue,part in product((282000,283000),('full','exclude'),(34,35),(0,4)):
        yield (HERE/'intervene.py',out/f'{seed}-{m}-c{cue}-p{part}',weights/f'{seed}-{m}-s96',seed,m,cue,part)
    yield HERE/'audit.py',out


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('weights',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--list',action='store_true');a=p.parse_args()
    for name in ('OPENBLAS','MKL','OMP','NUMEXPR'):os.environ[name+'_NUM_THREADS']='1'
    commands=list(jobs(a.weights.resolve(),a.out.resolve()))
    if not a.list:
        for _,_,checkpoint,*rest in commands[:-1]:
            for f in ('shared.npz','train.json'):
                if not (checkpoint/f).is_file():raise FileNotFoundError(checkpoint/f)
        a.out.mkdir(parents=True,exist_ok=False)
    for command in commands:
        if any((d/'STOP').exists() for d in (a.out,a.weights,HERE)):raise SystemExit('STOP')
        cmd=[sys.executable,'-B',*map(str,command)];print(subprocess.list2cmdline(cmd),flush=True)
        if not a.list:subprocess.run(cmd,check=True)
