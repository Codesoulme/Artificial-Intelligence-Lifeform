"""Recreate T1218 from the local frozen checkpoints."""
import sys,os,argparse,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent


def commands(base,gates,projections,out):
    for s in (282000,283000):
        for m in ('cue','constant'):
            for c in (34,35):
                yield (HERE/'replay.py',out/f'{s}-{m}-c{c}',base/f'{s}-exclude-s96',
                       gates/f'{s}-{m}-s96',s,m,projections/f'{s}-{m}-s96',c)
    yield HERE/'audit_replay.py',out


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ('base','gates','proj','out'):cli.add_argument(k,type=Path)
    cli.add_argument('--list',action='store_true');args=cli.parse_args()
    for k in ('OPENBLAS','MKL','OMP','NUMEXPR'):os.environ[k+'_NUM_THREADS']='1'
    if not args.list:args.out.mkdir(parents=True,exist_ok=False)
    for cmd in commands(*(p.resolve() for p in (args.base,args.gates,args.proj,args.out))):
        if (HERE/'STOP').exists() or (args.out/'STOP').exists():raise SystemExit('STOP')
        call=[sys.executable,'-B',*map(str,cmd)];print(subprocess.list2cmdline(call),flush=True)
        if not args.list:subprocess.run(call,check=True)
