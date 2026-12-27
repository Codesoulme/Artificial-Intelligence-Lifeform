"""Disagreement as a warning, without changing the measured answers."""
from pathlib import Path
from collections import defaultdict
import gzip, hashlib, json, sys, time

HERE = Path(__file__).resolve().parent
def read(p):
    raw = p.read_bytes()
    return json.loads(gzip.decompress(raw) if p.suffix=='.gz' else raw)


def digest(p):
    raw = p.read_bytes()
    return hashlib.sha256(raw if p.suffix=='.gz' else raw.replace(b'\r\n',b'\n')).hexdigest()


def replay():
    rows={}
    for seed in (282000,283000):
        for cue in (34,35):
            key=f'{seed}-c{cue}.json.gz'; sources=[]
            for folder in ('amend_1242','erase_1244','novel_1245'):
                src=HERE.parent/folder/'results'; assert digest(src/key)==read(src/'records.json')[key]
                sources.append(read(src/key)['rows'])
            for n,(old,first,second) in enumerate(zip(*sources,strict=True)):
                assert old['before']==first['before'] and old['steps'][:6]==first['steps'][:6]
                for batch,r,base in [('A',first,old['after']),('B',second,second['baseline'])]:
                    for stage,obs in [('before',r['before']),('ordinary',base),('projected',r['after'])]:
                        seq=r['steps'][:6 if stage=='before' else 7]
                        last={e['item']:(t,e['receipt']) for t,e in enumerate(seq,1)}
                        for i in range(6):
                            assert sum(obs['coverage'][i+2])>1.98 and obs['scope'][i+2]>.5
                            a,b=obs['score'][i+2]; c=[(x+y)/2 for x,y in zip(a,b,strict=True)]
                            ans=[x.index(max(x)) for x in (a,b,c)]
                            t,gold=last[i]
                            name=f'{batch}-{seed}-{cue}-{n:02}-{stage}-{i}'
                            rows[name]=dict(answers=ans,gold=gold,lag=len(seq)-t,changed=i==r['steps'][6]['item'],
                                tie=any(x.count(max(x))>1 for x in (a,b,c)),state=obs['state'])
    assert len(rows)==3456
    return rows


def score(rows):
    cells=defaultdict(lambda:defaultdict(int)); episodes=defaultdict(set); flagged=defaultdict(set)
    for name,r in rows.items():
        batch,seed,cue,n,stage,i=name.split('-'); ep=(batch,seed,cue,n)
        a,b,c=r['answers']; y=r['gold']
        for g in [stage,stage+'-'+batch,stage+'-lag'+str(r['lag']),stage+('-slot' if r['changed'] else '-other')]:
            z=cells[g];episodes[g].add(ep)
            if a!=b: flagged[g].add(ep)
            z['count']+=1;z['layer2']+=a!=y;z['layer4']+=b!=y;z['mean']+=c!=y
            z['warn']+=a!=b;z['caught']+=a!=b and c!=y;z['missed']+=a==b and c!=y
            z['false']+=a!=b and c==y;z['ties']+=r['tie']
    for g,z in cells.items():z.update(episodes=len(episodes[g]),affected=len(flagged[g]))
    checks={g:z['missed']==0 and z['false']*100<=z['count']-z['mean'] for g,z in cells.items() if g in ('before-A','before-B')}
    return dict(cells={k:dict(v) for k,v in cells.items()},checks=checks,passed=all(checks.values()))


if __name__ == '__main__':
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
    print('Replayed',len(rows),'queries. All conditions passed:',doc['passed'])
