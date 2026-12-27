"""T1251: trace first and recurrent read errors, unchanged values only."""
from pathlib import Path
from collections import defaultdict
import gzip, hashlib, json, sys, time

HERE = Path(__file__).resolve().parent
def pick(x):return x.index(max(x))


def read(p):
    raw = p.read_bytes()
    return json.loads(gzip.decompress(raw) if p.suffix=='.gz' else raw)


def digest(p):
    raw = p.read_bytes()
    return hashlib.sha256(raw if p.suffix=='.gz' else raw.replace(b'\r\n',b'\n')).hexdigest()


SOURCE=HERE.parent/'successive_1250/results'
TAGS=('original','original_local','clear','clear_local')


def replay():
    hashes=read(SOURCE/'records.json')
    for k in ('score.json','decisions.json.gz'):assert digest(SOURCE/k)==hashes[k]
    rows=read(SOURCE/'decisions.json.gz');out={};past=set()
    for name,r in sorted(rows.items()):
        ep,t=name.rsplit('-',1);prev=rows.get(ep+'-'+str(int(t)-1));i=r['slot']
        assert (prev is None)==(t=='1')
        by={}
        for tag in TAGS:
            s=r['arms'][tag];p=s['protected'];events=[];targets=[]
            for j,v in enumerate(r['labels']):
                if v is None:continue
                key=ep,tag,j
                if j==i:
                    past.discard(key);continue
                assert prev['labels'][j]==v
                old=prev['arms'][tag]['protected'][j]
                if p[j]!=v:
                    kind='persistent' if old!=v else 'recur' if key in past else 'first'
                    past.add(key)
                else:kind='recover' if old!=v else 'stable'
                events.append(dict(item=j,truth=v,old=old,new=p[j],kind=kind,same=i//3==j//3,
                    copied=p[j]!=v and p[j]==r['labels'][i],revised=j in r['priorChanges']))
            for side,u in enumerate(s['targets']):
                expected=r['table'][side];a=3*side;correct=p[a:a+3]==r['labels'][a:a+3]
                if expected['kind']!='complete':assert u['answer'] is None;continue
                gold=expected['gold'];kind='ok' if u['answer']==gold else 'held' if u['answer']==None else 'wrong'
                targets.append(dict(side=side,correct=correct,kind=kind,raw=u['raw'],gold=gold,same=i//3==side))
            by[tag]=dict(events=events,targets=targets,current=p[i]!=r['labels'][i],state=s['state'])
        out[name]=dict(slot=i,observed=r['labels'][i],by=by)
    assert len(out)==864
    return out


FIELDS='n current prior stable first recur persistent recover new copied revisedError complete wrong held cleanWrong cleanHeld rawWrong cleanRawWrong'.split()


def score(rows):
    cells=defaultdict(lambda:defaultdict(lambda:dict.fromkeys(FIELDS,0)))
    for name,r in rows.items():
        seed,cue,n,t=name.split('-')
        for tag,b in r['by'].items():
            def count(k,u=None):
                for g in ['all',seed,'step'+t,'teach' if int(t)<=6 else 'amend',*(['same' if u['same'] else 'other'] if u else [])]:
                    cells[g][tag][k]+=1
            count('n')
            if b['current']:count('current')
            for x in b['events']:
                count('prior',x);count(x['kind'],x)
                if x['kind'] in ('first','recur'):
                    count('new',x)
                    if x['copied']:count('copied',x)
                if x['revised'] and x['new']!=x['truth']:count('revisedError',x)
            for x in b['targets']:
                count('complete',x)
                if x['kind']!='ok':
                    count(x['kind'],x)
                    if x['correct']:count('clean'+x['kind'].title(),x)
                if x['raw']!=x['gold']:
                    count('rawWrong',x)
                    if x['correct']:count('cleanRawWrong',x)
    a=cells['all']['clear_local']
    return dict(cells={k:dict(v) for k,v in cells.items()},
        cross=cells['other']['clear_local']['new']>0,independentRank=a['cleanWrong']>0)


if __name__ == '__main__':
    if not __debug__:raise SystemExit('enable assertions')
    start = time.perf_counter_ns(); rows = replay(); doc = score(rows)
    timing = dict(count=len(rows),ns=time.perf_counter_ns()-start)
    if len(sys.argv)==1:
        dst = HERE/'results'
        assert read(dst/'score.json') == doc and read(dst/'decisions.json.gz') == rows
        assert all(digest(dst/k)==v for k,v in read(dst/'records.json').items())
    else:
        dst = Path(sys.argv[1]); dst.mkdir(exist_ok=True)
        for k,v in [('score.json',doc),('decisions.json.gz',rows),('timing.json',timing)]:
            raw = (json.dumps(v,sort_keys=True,indent=2)+'\n').encode()
            with (dst/k).open('xb') as f:
                f.write(gzip.compress(raw,mtime=0) if k.endswith('.gz') else raw)
    print('Replayed',len(rows),'steps. Cross-task onsets:',doc['cross'],'Wrong despite exact recall:',doc['independentRank'])
