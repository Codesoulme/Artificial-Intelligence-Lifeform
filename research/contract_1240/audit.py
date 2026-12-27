"""Audit every prefix from the T1234 stream and enumerate compatible target values."""
from collections import defaultdict, Counter
from pathlib import Path
from itertools import permutations
import json, gzip, sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent/'mixed_1234/results'


def read(p):
    return json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes())


def audit(out, features=HERE/'results'):
    rows = read(out/'decisions.json.gz'); doc = read(out/'score.json')
    done = set(); groups = defaultdict(list); counts = Counter()
    for seed in (282000,283000):
        for first in (34,35):
            more = read(features/f'{seed}-c{first}.json.gz')
            for start in (0,8,16):
                data = read(ROOT/f'{seed}-c{first}-p{start+1}/trace.json.gz')
                for b in data['batches']:
                    mode = b['mode']
                    for n,r in enumerate(b['rows'],start):
                        for i,s in enumerate(r['steps']):
                            assert s['item']==3*((first+i)%2)+i//2
                            for j in range(2):
                                c = 34+j; length = (i+1+(first==c))//2
                                hist = [w['receipt'] for w in r['steps'][:i+1] if w['item']//3==j]
                                assert len(hist)==length
                                if mode=='UU':
                                    support = sorted({p[3] for p in permutations(range(4)) if list(p[:length])==hist})
                                    kind = 'unique' if length==3 else 'early'
                                    cases = {kind:([c,True],support), 'missing':([None,False],[0,1,2,3]),
                                             'other':([35-j,True],[0,1,2,3]),'claim':([c,False],[0,1,2,3])}
                                    if length==3: cases['lie'] = ([c,True],sorted(hist))
                                elif mode[j]=='D' and length==3:
                                    assert hist[0]==hist[2]!=hist[1]
                                    cases = {'conflict':([c,True],[0,1,2,3])}
                                else: continue
                                e = s['value'][j]; a,b2,*_ = sorted(e)
                                active = [s['scope'][x]>.5 and sum(s['coverage'][x])/2>.99 for x in range(len(s['scope']))]
                                if i<5:
                                    z = more[f'{n:02}-{mode}-{i+1}']; assert z['state']==s['updated']
                                    active.extend(sum(f)/2>.125 and sum(v)/2>.99 for f,v in zip(z['fraction'],z['coverage'],strict=True))
                                ready = s['scope'][j]>.5 and not active[j] and sum(e)>0
                                full = all(active[2+3*j:5+3*j]); raw = e.index(a)
                                if ready: assert raw==s['rank'][j].index(max(s['rank'][j]))
                                for world,(notice,ys) in cases.items():
                                    key = f'{seed}-{first}-{n:02}-{mode}-{i+1}-{c}-{world}'
                                    assert key not in done; done.add(key); counts[world]+=1
                                    v = rows[key]; assert v['seen']==hist and v['notice']==notice
                                    assert v['state']==s['updated'] and v['possible']==ys
                                    bound = world in ('unique','early','lie','conflict')
                                    enabled = dict(scoped=bound and full,coverage=full,promise=bound,
                                        unbound=full and (bound or world=='other'),
                                        margin=sum(e)>0 and (b2-a)/sum(e)>=1/8)
                                    answers = {k:raw if ready and val else None for k,val in enabled.items()}
                                    answers['lookup'] = None
                                    answers['symbolic'] = 6-sum(hist) if world in ('unique','lie') else None
                                    assert answers==v['choices']
                                    if world=='lie':
                                        twin = rows[key[:-3]+'unique']
                                        assert all(twin[f]==v[f] for f in ('choices','state','seen','notice'))
                                        assert set(ys).isdisjoint(twin['possible'])
                                    for g in ('all',f'{seed}-{first}'): groups[g,world].append(v)
    assert done==set(rows) and counts==dict(unique=288,early=864,missing=1152,other=1152,
                                           claim=1152,lie=288,conflict=288)
    assert set(groups)=={(g,w) for g,ws in doc['cells'].items() for w in ws}
    for (g,world),items in groups.items():
        result = doc['cells'][g][world]
        assert result.keys()==items[0]['choices'].keys()
        for k,z in result.items():
            choices = [(r['choices'][k],r['possible']) for r in items]
            issued = [(x,ys) for x,ys in choices if x is not None]
            assert z==dict(n=len(items),issued=len(issued),worlds=sum(len(ys) for x,ys in choices),
                wrongWorlds=sum(len(ys)-(x in ys) for x,ys in issued),
                right=sum(len(ys)==1 and x in ys for x,ys in issued),
                disagree=sum(r['choices'][k]!=r['choices']['symbolic'] for r in items))
    flags = {}
    for g in doc['cells']:
        flags[g] = dict(unique=all(r['choices']['scoped']==r['possible'][0] for r in groups[g,'unique']),
            cautious=all(r['choices']['scoped'] is None for w in ('early','other','claim','missing') for r in groups[g,w]),
            conflict=all(r['choices']['scoped'] is None for r in groups[g,'conflict']))
    assert flags==doc['checks'] and all(all(x.values()) for x in flags.values())==doc['passed']
    print('Audited',len(rows),'cases, seven policies, four strata, and 288 indistinguishable pairs')


if __name__=='__main__':
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'results', Path(sys.argv[2]) if len(sys.argv)>2 else HERE/'results')
