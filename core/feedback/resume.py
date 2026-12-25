"""Resume a synthetic four-layer individual across a process boundary."""
import os,sys,subprocess,json,argparse
from pathlib import Path
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT),str(ROOT.parent/'journey')]
from journey import world
from continue1140 import CUT,make_stream,segment,start_from,digest,score,encode


def read(path):return json.loads(path.read_bytes())


def step(dest,i,phase):
    w=read(ROOT/f'time_weights{i}.json');reference=read(ROOT/'report_1140.json')[i]
    def put(name,v):
        with (dest/name).open('xb') as f:f.write(encode(v)+b'\n')
    if phase=='before':
        last=read(ROOT/f'origin{i}.json');assert last['sha256']==reference['origin']
        public,steps,answers=make_stream(i,world(112800+i,True))
        s=start_from(last,w,public,'online');a=segment(s,digest(s),w,public,steps[:CUT])
        assert a['initial']==last['places'] and a['rules']==last['rules'] and a['sha256']==reference['mid']
        put('public.json',public);put('second.json',steps[CUT:]);put('before.json',a)
        put('checkpoint.json',dict(snapshot=a['snapshot'],sha256=a['sha256']))
    elif phase=='after':
        z=read(dest/'checkpoint.json');assert z['sha256']==reference['mid']
        b=segment(z['snapshot'],z['sha256'],w,read(dest/'public.json'),read(dest/'second.json'))
        assert b['sha256']==reference['final'];put('after.json',b)
    elif phase=='verify':
        a=read(dest/'before.json');b=read(dest/'after.json');trace=a['trace']+b['trace']
        assert a['rules']==b['rules'] and a['trace'][-1]['places']==b['initial']
        public,steps,answers=make_stream(i,world(112800+i,True));last=read(ROOT/f'origin{i}.json')
        for arm in ('online','half'):
            s=start_from(last,w,public,arm);live=segment(s,digest(s),w,public,steps)
            assert not live['refused'] and live['rules']==last['rules']
            if arm=='online':assert live['trace']==trace and live['snapshot']==b['snapshot']
            assert score(live['trace'],answers)==reference[arm]
        print('Seed',112800+i,'matched all 96 steps, original rules and both comparisons. Research criteria met:',reference['passed'])


def main():
    if not __debug__:raise SystemExit('Enable assertions')
    cli=argparse.ArgumentParser();cli.add_argument('folder',type=Path);cli.add_argument('--index',type=int,choices=range(3),default=0)
    cli.add_argument('--phase',choices=('before','after','verify'),help=argparse.SUPPRESS)
    args=cli.parse_args();dest=args.folder.resolve()
    if args.phase:return step(dest,args.index,args.phase)
    dest.mkdir(parents=True,exist_ok=False)
    for phase in ('before','after','verify'):
        subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),str(dest),'--index',str(args.index),'--phase',phase],check=True)


if __name__=='__main__':main()
