"""Rebuild T1217 from local T1203b, T1210b and T1212 outputs."""
import os,subprocess,sys,argparse
from pathlib import Path
HERE=Path(__file__).resolve().parent


def commands(base,gates,projections,out):
    groups=[(seed,arm) for seed in (282000,283000) for arm in ('cue','constant')]
    def args(s,a):return base/f'{s}-exclude-s96',gates/f'{s}-{a}-s96',s,a,projections/f'{s}-{a}-s96'
    for s,a in groups:yield HERE/'check.py',out/f'{s}-{a}-check',*args(s,a)
    for s,a in groups:
        for c in (34,35):
            key=f'{s}-{a}-c{c}';parts=[]
            for i in range(0,16,4):
                d=out/f'part-{key}-{i}';parts.append(d)
                yield HERE/'measure.py',d,*args(s,a),c,i
            yield HERE.parent/'pairing_1202/combine.py',out/key,*parts
    yield HERE/'verify.py',out


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ('base','gates','projections','output'):cli.add_argument(k,type=Path)
    cli.add_argument('--list',action='store_true');args=cli.parse_args()
    for name in ('OPENBLAS','MKL','OMP','NUMEXPR'):os.environ[name+'_NUM_THREADS']='1'
    if not args.list:args.output.mkdir(exist_ok=False,parents=True)
    for cmd in commands(args.base.resolve(),args.gates.resolve(),args.projections.resolve(),args.output.resolve()):
        if (args.output/'STOP').exists() or (HERE/'STOP').exists():raise SystemExit('STOP')
        call=[sys.executable,'-B',*map(str,cmd)];print(subprocess.list2cmdline(call),flush=True)
        if not args.list:subprocess.run(call,check=True)
