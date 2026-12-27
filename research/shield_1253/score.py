"""T1253. Matched constrained and baseline nine-step histories, coverage-only recall."""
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


def decode(s,local):
    personal = [sum(v)>1.98 and (local or on>.5) for v,on in zip(s['coverage'],s['scope'],strict=True)]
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




ARMS=('original','clear')


def measure(r,slot,y,local):
    out=decode(r,local); a,b=r['score'][slot+2]
    avg=[(x+z)/2 for x,z in zip(a,b)]
    out.update(layers=[pick(a),pick(b)],margin=avg[y]-max(v for j,v in enumerate(avg) if j!=y))
    return out


def replay(features=HERE/'results'):
    source=HERE.parent/'successive_1250/results'
    rows={};records=read(source/'records.json');ref=read(source/'decisions.json.gz')
    assert all(digest(source/k)==v for k,v in records.items() if k.endswith('.gz'))
    for seed in (282000,283000):
        for cue in (34,35):
            docs={tag+suffix:read(path/f'{seed}-c{cue}-{tag}.json.gz') for tag in ARMS
                  for path,suffix in [(source,''),(features,'_shield')]}
            for tag,doc in docs.items():
                assert (doc['seed'],doc['first'],doc['mode'])==(seed,cue,tag.split('_')[0])
                assert all(doc[k]==docs['original'][k] for k in ('questions','identity','projection','extra','personalBytes'))
            for n in range(24):
                cases={tag:d['rows'][n] for tag,d in docs.items()}; known={}
                assert len({r['initial'] for r in cases.values()})==1
                for tag in ARMS:
                    left=cases[tag]['steps'];right=cases[tag+'_shield']['steps']
                    for j in range(7):
                        assert all(left[j][k]==right[j][k] for k in ('pre','native','prepared','projection'))
                        if j<6:assert left[j]['read']['state']==right[j]['end'] and right[j]['read'] is None
                changed=[]
                for step in range(9):
                    events={tag:r['steps'][step] for tag,r in cases.items()}
                    (i,y),={(z['item'],z['receipt']) for z in events.values()}
                    assert (i in known)==(step>=6)
                    if step>=6:assert i not in changed and known[i]!=y
                    known[i]=y
                    arms={}
                    for tag,z in events.items():
                        raw=z['read'] if step>=6 else events[tag.split('_')[0]]['read']
                        arms[tag]=measure(raw,i,y,True)
                        if tag in ARMS:assert arms[tag]==ref[f'{seed}-{cue}-{n:02}-{step+1}']['arms'][tag+'_local']
                    table=[]
                    for side in (0,1):
                        ys=[v for j,v in known.items() if j//3==side]
                        kind='early' if len(ys)<3 else 'conflict' if len(set(ys))<3 else 'complete'
                        table.append(dict(kind=kind,gold=6-sum(ys) if kind=='complete' else None))
                    rows[f'{seed}-{cue}-{n:02}-{step+1}']=dict(slot=i,labels=[known.get(j) for j in range(6)],
                        arms=arms,table=table,priorChanges=changed.copy())
                    if step>=6:changed.append(i)
    assert len(rows)==864
    return rows


def evaluate(r,tag):
    s=r['arms'][tag]; i=r['slot']; labels=r['labels'];pred=s['protected']
    z=defaultdict(int);z['n']=1;errors=[]
    z['last']=int(pred[i]!=labels[i]);z['warn']=int(s['layers'][0]!=s['layers'][1])
    for j,v in enumerate(labels):
        if v is None:continue
        if j!=i:
            z['prior']+=1;z['previous']+=v!=pred[j]
        if v!=pred[j]:errors.append(f'item{j}')
    for j in r['priorChanges']:
        z['retain']+=1;z['forgot']+=labels[j]!=pred[j]
    for j,x in enumerate(pred[6:]):
        if x!=j%4:errors.append(f'old{j}');z['old']+=1
    for j,on in enumerate(s['active']):
        if on!=(2<=j<8 and labels[j-2] is not None):errors.append(f'route{j}');z['route']+=1;z['open' if on else 'miss']+=1
    for j,t in enumerate(r['table']):
        a=s['targets'][j];z[t['kind']]+=1
        if a['answer']!=t['gold']:errors.append(f'target{j}');z[t['kind']+'Err']+=1
        if r['priorChanges']:
            z['changedErr' if j==i//3 else 'otherErr']+=a['answer']!=t['gold']
        if t['kind']=='complete':
            z['held']+=a['answer'] is None;z['rawErr']+=a['raw']!=t['gold']
    return z,set(errors)


FIELDS='n last warn prior previous old route open miss early earlyErr conflict conflictErr complete completeErr held rawErr gained lost badSteps retain forgot changedErr otherErr new same cross rawClean'.split()


def score(rows):
    cells=defaultdict(lambda:defaultdict(lambda:dict.fromkeys(FIELDS,0)))
    for name,r in rows.items():
        seed,cue,n,t=name.split('-')
        for tag in r['arms']:
            base=evaluate(r,tag.split('_')[0])[1]
            z,bad=evaluate(r,tag);z['gained']=len(base-bad);z['lost']=len(bad-base);z['badSteps']=int(bool(bad))
            p=r['arms'][tag]['protected'];slot=r['slot']
            if int(t)>=7:
                prev=rows[name[:-1]+str(int(t)-1)]['arms'][tag]['protected']
                for j,y in enumerate(r['labels']):
                    if j!=slot and y==prev[j] and y!=p[j]:
                        z['new']+=1;z['same' if slot//3==j//3 else 'cross']+=1
                for j,q in enumerate(r['arms'][tag]['targets']):
                    start=j*3
                    if q['raw']!=r['table'][j]['gold'] and p[start:start+3]==r['labels'][start:start+3]:z['rawClean']+=1
            for group in ('all','teach' if int(t)<=6 else 'amend',seed+'-'+cue,'step'+t,'order'+str(int(n)//8)):
                for k,v in z.items():cells[group][tag][k]+=v
    checks={}
    for k,v in cells['amend'].items():
        checks[k]=dict(protected=not any(v[m] for m in ('new','last','forgot','old','route')),
            improved=v['gained']>0 and not v['lost'],clean=cells['all'][k]['badSteps']==0)
    p=checks['clear_shield']
    return dict(cells={g:dict(v) for g,v in cells.items()},checks=checks,passed=p['protected'] and p['improved'])


if __name__ == '__main__':
    if not __debug__:raise SystemExit('enable assertions')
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
    print('Replayed',len(rows),'steps. Protection criteria passed:',doc['passed'])
