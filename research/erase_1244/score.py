"""Score projected replacement paired against T1242, retaining both write and no-write controls."""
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


def decode(s):
    personal = [sum(v)>1.98 and on>.5 for v,on in zip(s['coverage'],s['scope'],strict=True)]
    choices = []
    for i,active in enumerate(personal):
        u,v = s['score'][i]
        choices.append(pick([x+y for x,y in zip(u,v)]) if active else pick(s['rank'][i]))
    targets = []
    for j in (0,1):
        idx = range(2+3*j,5+3*j)
        ready = s['scope'][j]>.5 and not personal[j] and all(personal[i] for i in idx)
        distinct = len({choices[i] for i in idx})==3
        targets.append(dict(raw=choices[j],covered=ready,distinct=distinct,
                            answer=choices[j] if ready and distinct else None))
    return dict(state=s['state'], targets=targets, active=personal, protected=choices[2:])


BASE=HERE.parent/'amend_1242/results'


def replay(features=HERE/'results'):
    rows = {}
    for seed in (282000,283000):
        for cue in (34,35):
            src = read(features/f'{seed}-c{cue}.json.gz')
            file=f'{seed}-c{cue}.json.gz'
            assert digest(BASE/file)==read(BASE/'records.json')[file]
            ref=read(BASE/file)
            assert all(ref[k]==src[k] for k in ('questions','identity','projection','extra','personalBytes'))
            assert src['seed']==seed and src['first']==cue and len(src['rows'])==24
            for n,r in enumerate(src['rows']):
                baseline=ref['rows'][n]
                assert baseline['initial']==r['initial'] and baseline['steps'][:6]==r['steps'][:6] and baseline['before']==r['before']
                assert all(r['steps'][6][k]==baseline['steps'][6][k] for k in ('item','pre','receipt'))
                assert r['nativePre']==baseline['steps'][6]['native']
                assert r['interim'] not in (r['before']['state'],r['after']['state'])
                assert len(r['erase'])==2
                error=max(z['after']/z['before'] for z in r['erase'].values())
                assert error<=1e-4
                before = decode(r['before']); after = decode(r['after'])
                steps = r['steps']; k = steps[6]['item']
                old = [dict((x['item'],x['receipt']) for x in steps[:6])[i] for i in range(6)]
                new = old.copy(); new[k] = steps[6]['receipt']
                table = [6-sum(new[3*j:3*j+3]) for j in range(2)]
                rows[f'{seed}-{cue}-{n:02}'] = dict(before=before,after=after,baseline=decode(baseline['after']),error=error,slot=k,old=old,new=new,table=table)
    return rows


def summarize(rows):
    z = defaultdict(int)
    for r in rows:
        z['n']+=1; k=r['slot']; j=k//3; gold=r['table'][j]
        y0,y1=[r[t]['targets'][j] for t in ('baseline','after')]
        z['recovered']+=y0['answer']!=gold and y1['answer']==gold
        z['lost']+=y0['answer']==gold and y1['answer']!=gold
        z['rawLoss']+=y0['raw']==gold and y1['raw']!=gold
        z['rawGain']+=y0['raw']!=gold and y1['raw']==gold
        for name in ('before','after','baseline'):
            v = r[name]; target=v['targets'][j]; y=target['answer']; a=v['protected'][k]
            z[name+'Other']+=v['targets'][1-j]['answer']==r['table'][1-j]
            z[name+'Read']+=a==r['new'][k]
            z[name+'Stale']+=a==r['old'][k]
            z[name+'Right']+=y==gold
            z[name+'Raw']+=target['raw']==gold
            z[name+'CoverageRight']+=target['covered'] and target['raw']==gold
            z[name+'Held']+=y is None
            z[name+'Lack']+=not target['covered']
            z[name+'Wrong']+=y is not None and y!=gold
            z[name+'OldErrors']+=sum(x!=i%4 for i,x in enumerate(v['protected'][6:]))
            z[name+'Misroute']+=sum(p!=(2<=i<8) for i,p in enumerate(v['active']))
            z[name+'Damage']+=sum(x!=r['old'][i] for i,x in enumerate(v['protected'][:6]) if i!=k)
    return dict(z)


def score(rows):
    groups = defaultdict(list)
    for key,r in rows.items():
        for g in ['all',key.rsplit('-',1)[0],'pos'+str(1+r['slot']%3),'side'+str(34+r['slot']//3)]:groups[g].append(r)
    cells = {g:summarize(v) for g,v in groups.items()}; checks={}
    for g,z in cells.items():
        if '-' not in g:continue
        assert z['n']==24
        checks[g]=dict(improve=z['afterRight']-z['baselineRight']>=8,before=z['beforeHeld']==z['beforeOther']==z['beforeStale']==24,
            new=z['afterRead']>=22, transfer=z['afterRight']>=22, gain=z['afterRight']-z['beforeRight']>=18,
            protect=z['afterOther']==24 and not any(z[t+u] for t in ('before','after') for u in ('OldErrors','Misroute','Damage')))
    return dict(cells=cells,checks=checks,passed=all(all(f.values()) for f in checks.values()))


if __name__ == '__main__':
    start = time.perf_counter_ns(); rows = replay(Path(sys.argv[2]) if len(sys.argv)>2 else HERE/'results'); doc = score(rows)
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
    print('Replayed',len(rows),'queries. All conditions passed:',doc['passed'])
