"""Rebuild T1207 locally in an empty directory. Weights stay local between jobs."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent


def commands(root):
    for seed in (282000,283000):
        yield HERE/'learn.py',root/f'{seed}-base',seed,'base'
    for seed in (282000,283000):
        for m in ('ordinary','paired','rank'):
            previous=root/f'{seed}-base'
            for i in range(0,96,24):
                dest=root/f'{seed}-{m}-s{i+24}'
                yield HERE/'learn.py',dest,seed,m,i,previous
                previous=dest
    for seed in (282000,283000):
        for m in ('ordinary','paired','rank'):
            for cue in (34,35):
                key=f'{seed}-{m}-c{cue}';parts=[]
                for j in range(0,16,4):
                    part=root/f'part-{key}-{j}';parts.append(part)
                    yield HERE/'measure.py',part,root/f'{seed}-{m}-s96',seed,m,cue,j
                yield HERE.parent/'pairing_1202/combine.py',root/key,*parts
    yield HERE/'audit.py',root


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('directory',type=Path);cli.add_argument('--list',action='store_true')
    args=cli.parse_args();out=args.directory.resolve()
    for name in ('OPENBLAS','OMP','MKL','NUMEXPR'):os.environ[name+'_NUM_THREADS']='1'
    if not args.list:out.mkdir(exist_ok=False,parents=True)
    for cmd in commands(out):
        if (out/'STOP').exists() or (HERE/'STOP').exists():raise SystemExit('STOP')
        call=[sys.executable,'-B',*map(str,cmd)];print(subprocess.list2cmdline(call),flush=True)
        if not args.list:subprocess.run(call,check=True)
