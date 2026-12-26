"""Reproduce T1220 offline with the three frozen inputs from prior studies."""
import sys,os,argparse,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent


def commands(base,gates,projections,out):
    def start(s):return base/f'{s}-exclude-s96',gates/f'{s}-cue-s96',s,projections/f'{s}-cue-s96'
    for s in (282000,283000):yield HERE/'check.py',out/f'{s}-check',*start(s)
    for s in (282000,283000):
        for arm in ('original','margin'):
            previous=[]
            for i in range(0,96,24):
                dest=out/f'{s}-{arm}-s{i+24}'
                yield HERE/'fit_margin.py',dest,*start(s),arm,i,*previous
                previous=[dest]
    for s in (282000,283000):
        for arm in ('original','margin'):
            for c in (34,35):
                key=f'{s}-{arm}-c{c}';parts=[]
                for i in (0,4,8,12):
                    d=out/f'part-{key}-{i}';parts.append(d)
                    yield HERE/'measure.py',d,*start(s),arm,out/f'{s}-{arm}-s96',c,i
                yield HERE.parent/'pairing_1202/combine.py',out/key,*parts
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
