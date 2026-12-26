"""Rebuild T1208 locally in an empty directory. No weights are saved."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent


def commands(root):
    for seed in (282000,283000):
        for cue in (34,35):
            yield HERE/'probe.py',root/f'{seed}-c{cue}',seed,cue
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
