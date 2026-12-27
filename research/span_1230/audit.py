"""T1230 adapted from T1229. Recount using raw scores, unordered label sets and same-question twins."""
from pathlib import Path
import json,gzip,sys
from itertools import permutations
HERE=Path(__file__).resolve().parent


def read(p):
    return json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes())


def top(xs):return max(range(4),key=xs.__getitem__)


def replay(s,j,expected=None):
    u,v=s['before'][j],s['after'][j]
    e=sum(s['energy'][j])*.5
    delta=top([a-b for a,b in zip(v,u)])
    soft=s['scope'][j]>.5 and any(s['value'][j])
    route='personal' if e>1/8 else 'soft' if soft else 'base'
    answer=delta if e>1/8 else min(range(4),key=s['value'][j].__getitem__) if soft else top(u)
    assert (top(s['rank'][j]) if expected is None else expected)==answer
    return dict(route=route,answer=answer,native=top(v),delta=delta,empty=top(u),scope=s['scope'][j]>.5)


def audit(root,path):
    results=read(path);assert set(results)=={'282000','283000'}
    for seed,d in results.items():
        singles={}
        for cue in (34,35):
            for p in (1,17,33,49):
                doc=read(HERE.parent/f'holdout_1227/results/{seed}-c{cue}-p{p}/trace.json.gz')
                for b in doc['batches'][:2]:
                    assert b['mode']=='normal'
                    for r in b['rows']:
                        y=tuple(r['labels']);z=r['steps'][2]
                        if len(set(y))==3:singles[cue,y]=[top(v) for v in z['rank'][:4]]
        assert len(singles)==48
        ok=True;seen={}
        rows={r['state']:r for r in d['rows']}
        assert len(rows)==len(d['rows'])==96
        for f in root.glob(seed+'-c*-p*/trace.json.gz'):
            if f.parent.name.endswith('-p0'):continue
            trace=read(f)
            for b in trace['batches']:
                for row in b['rows']:
                    final=row['steps'][5];r=rows[final['updated']]
                    order=[s['item'] for s in row['steps']];first=34+order[0]//3
                    assert first==r['first']==trace['cue']
                    outcomes=[row['steps'][order.index(i)]['receipt'] for i in range(6)]
                    a=tuple(outcomes[:3]);v=tuple(outcomes[3:]);shift=int(a!=v)
                    assert shift==r['shift'] and list(a+v)==r['labels'][0]+r['labels'][1]
                    assert v==tuple((y+shift)%4 for y in a)
                    assert r['truth']==[(set(range(4))-set(y)).pop() for y in (a,v)]
                    assert r['single']==[singles[34,a],singles[35,v]]
                    assert replay(row['steps'][0],35-first)==r['unexposed']
                    pred=[replay(final,j) for j in range(24)]
                    assert pred[:8]==r['targets']+r['recall']
                    assert sum(z['answer']!=i%4 for i,z in enumerate(pred[8:]))==r['oldChanged']
                    assert sum(z['route']!='base' for z in pred[8:])==r['oldActive']
                    for j in range(24):
                        assert r['modes']['both'][j]==pred[j]['answer']
                        for m in ('original','valueOnly','gateOnly','swap','previous'):
                            z=final.copy()
                            if m=='previous':z['energy']=z['previousEnergy']
                            if m in ('original','valueOnly'):
                                z['energy']=z['baseEnergy'];z['scope']=z['baseScope']
                            if m in ('gateOnly','original'):z['value']=z['baseValue']
                            if m=='swap':z['value']=[final['value'][1],final['value'][0],*final['value'][2:]]
                            replay(z,j,r['modes'][m][j])
                    assert r['span']==[.5*(x+y) for x,y in final['coverage']]
                    assert r['fraction']==[.5*(x+y) for x,y in final['fraction']]
                    for i in range(24):
                        assert (r['span'][i]>.99 and r['fraction'][i]>.125)==(pred[i]['route']=='personal')
                    seen[first,shift,a]=r
        assert len(seen)==96
        for first in (34,35):
            for shift in (0,1):
                group=d['groups'][f'{first}-{shift}']
                block=[seen[first,shift,y] for y in permutations(range(4),3)]
                for field in ('single','answer','native','empty','delta'):
                    got=[]
                    for r in block:
                        y=r['truth']+sum(r['labels'],[])
                        z=([v[0] for v in r['single']]+sum([v[1:] for v in r['single']],[])) if field=='single' else [p[field] for p in r['targets']+r['recall']]
                        got.append([a==b for a,b in zip(y,z)])
                    tally=list(map(sum,zip(*got)));both=sum(a and b for a,b,*_ in got)
                    assert group[field]==dict(hits=tally[:2],recall=tally[2:],both=both)
                    if field=='answer':ok=ok and both>=22 and min(tally[2:])>=22
                assert group['old']==sum(r['oldChanged'] for r in block)
                assert group['falseOpen']==sum(p['route']=='personal' for r in block for p in r['targets'])
                assert group['bothSoft']==sum([p['route'] for p in r['targets']]==['soft','soft'] for r in block)
                assert group['same']==sum(len({p['answer'] for p in r['targets']})==1 for r in block)
                u=[r['unexposed'] for r in block]
                assert group['noEvidence']==dict(answered=24,active=sum(p['route']!='base' for p in u),change=sum(p['answer']!=p['empty'] for p in u))
                ok=ok and not (group['old'] or group['falseOpen'] or group['noEvidence']['active'] or group['noEvidence']['change'])
            for j in (0,1):
                same=follow=0
                for y in permutations(range(4),3):
                    a=seen[first,0,y];b=seen[first,1,tuple((v-j)%4 for v in y)]
                    assert a['labels'][j]==b['labels'][j]
                    same+=a['targets'][j]['answer']==b['targets'][j]['answer']
                    follow+=all(z['targets'][1-j]['answer']==z['truth'][1-j] for z in (a,b))
                passed=min(same,follow)>=22
                assert d['pairs'][f'{first}-fix{34+j}']==dict(stable=same,follow=follow,passed=passed)
                ok=ok and passed
        for k,g in d['groups'].items():
            first,shift=map(int,k.split('-'))
            batch=[seen[first,shift,y] for y in permutations(range(4),3)]
            counts={}
            for m in ('both','original','valueOnly','gateOnly','swap','previous'):
                v=[r['modes'][m] for r in batch]
                n=sum(r['truth']==z[:2] for r,z in zip(batch,v))
                counts[m]=n
                correct=sum(x==y for r,z in zip(batch,v) for x,y in zip(z[2:8],r['labels'][0]+r['labels'][1]))
                damage=sum(x!=i%4 for z in v for i,x in enumerate(z[8:]))
                assert g['modes'][m]==dict(both=n,recall=correct,old=damage)
            if shift:ok=ok and counts['both']>=12+max(counts['original'],counts['swap'])
            else:ok=ok and counts['both']>=counts['original']-2
        q=d['spanChecks'];miss=fix=added=old=raw=prior=0
        for r in seen.values():
            for j,y in enumerate(sum(r['labels'],[])):
                good=r['recall'][j]['answer']==y
                if r['modes']['previous'][j+2]==y:added+=not good
                elif r['recall'][j]['delta']==y:miss+=1;fix+=good
                else:prior+=1
            raw+=sum(x>.99 for x in r['span'][:2]+r['span'][8:])
            old+=sum(x>.99 and y>.125 for x,y in zip(r['span'][8:],r['fraction'][8:]))
        assert [miss,fix,added,prior,old,raw]==[q[k] for k in ('missed','corrected','newErrors','priorDelta','oldOpen','rawFalse')]
        assert (ok and miss==fix and not (added+old))==d['passed']
    print('Verified 192 paired episodes and 96 single-task controls')


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    if len(sys.argv)==1:audit(HERE/'results',HERE/'results/score.json')
    else:audit(*map(Path,sys.argv[1:]))
