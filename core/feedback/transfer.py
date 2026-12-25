"""Replay T1151 and continue a live four-layer individual with an actual restart."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT),str(ROOT.parent/'journey')]
import numpy as np
import journey
import continue1140 as old
import trust1151
import live1152 as live
from person import digest,encode


def read(path):
    return json.loads(path.read_bytes())


def start(i,branch,w):
    # Rebuild the earlier end state from the public origin, including pending claims.
    origin=read(ROOT/f'origin{i}.json')
    prior=read(ROOT/'report_1140.json')[i]
    assert origin['sha256']==prior['origin']
    public,steps,answers=old.make_stream(i,journey.world(112800+i,True))
    dual=read(ROOT/f'time_weights{i}.json')
    seed=old.start_from(origin,dual,public,'online')
    result=old.segment(seed,digest(seed),dual,public,steps)
    assert result['sha256']==prior['final'] and result['rules']==origin['rules']
    initial=live.migrate(result,public,w)
    stream,truth=live.timeline(i,answers,result['trace'],branch)
    return initial,public,stream,truth,result


def stage(dest,i,branch,phase):
    def save(name,obj):
        with (dest/name).open('xb') as f:
            f.write(encode(obj)+b'\n')
    bank=read(ROOT/f'context_weights{i}.json')
    w=bank['context']
    ref=read(ROOT/'report_1152.json')[i][branch]
    if phase=='after':
        q=read(dest/'checkpoint.json')
        assert q['sha256']==ref['mid']
        out=live.segment(q['snapshot'],q['sha256'],w,read(dest/'public.json'),
                         live.observe(read(dest/'remaining.json')),'adaptive')
        assert out['sha256']==ref['final']
        save('after.json',out)
        return
    s,public,steps,truth,previous=start(i,branch,w)
    assert s['origin']==ref['initial']
    def run(arm,table=False):
        return live.segment(s,digest(s),w,public,live.observe(steps),arm,table=table)
    if phase=='before':
        a=live.segment(s,digest(s),w,public,live.observe(steps[:live.CUT]),'adaptive')
        assert a['sha256']==ref['mid'] and a['initial']==previous['trace'][-1]['places']
        save('public.json',public)
        save('remaining.json',steps[live.CUT:])
        save('before.json',a)
        save('checkpoint.json',dict(snapshot=a['snapshot'],sha256=a['sha256']))
        return
    if branch=='change':
        arrays={arm:{k:np.asarray(x) for k,x in p.items()} for arm,p in bank.items()}
        assert trust1151.evaluate(i,arrays,check=True)==read(ROOT/'report_1151.json')[i]
    a,b=[read(dest/name) for name in ('before.json','after.json')]
    assert a['rules']==b['rules']==previous['rules'] and a['trace'][-1]['places']==b['initial']
    assert a['sha256']==digest(a['snapshot'])==ref['mid'] and b['sha256']==digest(b['snapshot'])==ref['final']
    trace=a['trace']+b['trace']
    full=run('adaptive')
    assert full['trace']==trace and full['snapshot']==b['snapshot']
    assert live.evaluate(trace,truth)==ref['adaptive'] and full['refused']==ref['refused']
    assert full['peak']==ref['peak'] and full['replays']==ref['replays'] and a['bytes']==ref['bytes']
    assert trace[63]['weight']==ref['weight16'] and trace[-1]['weight']==ref['weight_end']
    assert sum('shadow' in h for h in a['snapshot']['pending'])==ref['shadows']
    for arm in ('reset','inherit'):
        out=run(arm)
        assert out['rules']==a['rules']
        assert dict(metrics=live.evaluate(out['trace'],truth),refused=out['refused'],end=out['sha256'])==ref['controls'][arm]
    table=run('adaptive',True)['trace']
    assert live.evaluate(table,truth)==ref['table']
    assert [t for t in range(96) if trace[t]['places']!=table[t]['places']]==ref['mismatch']
    failures=[]
    for row,actual in zip(trace,truth):
        k=row['key']
        if row['places'][k]!=actual['values'][k]:
            failures.append(dict(t=row['t'],key=k,expected=actual['values'][k],observed=row['places'][k],claim=row['claim'],prior=row['prior']))
    assert len(failures)==96-ref['adaptive']['current']
    save('errors.json',failures)
    save('comparison.json',ref)
    print('Verified',i,branch,'96 steps. Correct after boundary:',ref['adaptive']['post'],'/ 48. Research criteria met:',ref['passed'])


def main():
    if not __debug__:
        raise SystemExit('Enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--index',type=int,choices=range(3),default=0)
    parser.add_argument('--branch',choices=live.SCENES,default='change')
    parser.add_argument('--phase',choices=('before','after','verify'),help=argparse.SUPPRESS)
    args=parser.parse_args()
    dest=args.folder.resolve()
    if args.phase:
        return stage(dest,args.index,args.branch,args.phase)
    dest.mkdir(parents=True,exist_ok=False)
    for phase in ('before','after','verify'):
        subprocess.run([sys.executable,'-I','-B',str(Path(__file__).resolve()),str(dest),
                        '--index',str(args.index),'--branch',args.branch,'--phase',phase],check=True)


if __name__=='__main__':
    main()
