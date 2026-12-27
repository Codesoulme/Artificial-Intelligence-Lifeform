"""Rebuild T1223 given the three local predecessor directories."""
import sys,os,argparse,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent


def commands(base,gates,projections,out):
    for stage in ('check','measure'):
        for s in (282000,283000):
            for arm in ('cue','constant'):
                pre=(base/f'{s}-exclude-s96',gates/f'{s}-{arm}-s96',s,arm,projections/f'{s}-{arm}-s96')
                if stage=='check':
                    yield HERE/'check.py',out/f'{s}-{arm}-check',*pre
                    continue
                for c in (34,35):
                    name=f'{s}-{arm}-c{c}';pieces=[]
                    for i in (0,4,8,12):
                        d=out/f'part-{name}-{i}';pieces.append(d)
                        yield HERE/'measure.py',d,*pre,c,i
                    yield HERE/'combine.py',out/name,*pieces
    yield HERE/'verify.py',out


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
