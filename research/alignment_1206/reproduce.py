"""Replay alignment probes using checkpoint directories from T1203b."""
import argparse,os,sys,subprocess
from pathlib import Path
from analyze import STEMS,ARMS
CONDITIONS=[f'{s}-c{c}' for s in STEMS for c in (34,35)]

HERE=Path(__file__).resolve().parent


def jobs(weights,output):
    for k in CONDITIONS:
        seed,m,c=k.split('-')
        for arm in ARMS:
            yield (HERE/'probe.py',output/f'{k}-{arm}',weights/f'{seed}-{m}-s96',seed,m,c[1:],arm)
    yield (HERE/'audit.py',output)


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
