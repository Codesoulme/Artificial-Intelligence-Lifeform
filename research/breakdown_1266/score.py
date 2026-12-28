"""Separate routing, layer and update errors in T1265, on immutable histories."""
from fractions import Fraction as Q
from collections import defaultdict,Counter
from pathlib import Path
from itertools import product
import sys
import time
HOME=Path(__file__).resolve().parent
sys.path.insert(0,str(HOME.parent))
from pool_1264.train import read,archive,select,save,digest


def feasible(pair,y):
    a,b=[[Q(v) for v in layer] for layer in pair]
    lo,hi=Q(0),Q(1)
    left=right=True
    for j in range(4):
        if j==y:
            continue
        intercept=b[y]-b[j]
        slope=a[y]-a[j]-intercept
        inclusive=y<j
        if slope==0:
            if intercept<0 or (not inclusive and intercept==0):
                return None
            continue
        z=-intercept/slope
        if slope>0:
            if z>lo:
                lo,left=z,inclusive
            elif z==lo:
                left &= inclusive
        else:
            if z<hi:
                hi,right=z,inclusive
            elif z==hi:
                right &= inclusive
    if hi<lo or (hi==lo and not (left and right)):
        return None
    return [str(lo),left,str(hi),right]


def intersect(spans):
    if None in spans:
        return False
    lo=max(Q(r[0]) for r in spans)
    hi=min(Q(r[2]) for r in spans)
    return lo<hi or (lo==hi and all((Q(r[0])<lo or r[1]) and (Q(r[2])>lo or r[3]) for r in spans))


def group(pred):
    return [6-sum(p) if None not in p and len(set(p))==3 else None for p in
            [pred[i:i+3] for i in range(0,12,3)]]


def highest(vals):
    return vals.index(max(vals))


def analyze():
    ref=archive('interleave_1265','decisions.json.gz')
    fit=archive('pool_1264','fit.json')['curve']['24']
    rows={}
    for seed,cue in product((282000,283000),(34,35)):
        doc=archive('interleave_1265',f'{seed}-c{cue}.json.gz')
        q=list(map(tuple,doc['questions']))
        for j,episode in enumerate(doc['rows']):
            seen=[]
            prior=None
            for step,e in enumerate(episode['steps'],1):
                key=f'{seed}-{cue}-{j}-{step:02}'
                r=ref[key]
                slot=e['item']
                current=q[4+slot]
                if current not in seen:
                    seen.append(current)
                obs=e['read']
                coverage=[sum(c)/2 for c in obs['coverage']]
                active=[v>.99 for v in coverage]
                checked=[on and x in seen for on,x in zip(active,q)]
                assert active==r['active'] and all((q[i+4] in seen)==(y is not None) for i,y in enumerate(r['labels']))
                pool=[(x,r['raw'][q.index(x)-4]) for x in seen if checked[q.index(x)]]
                answers=[select(x,pool,fit[str(x[2])]['winners']) for x in q[:4]]
                masked=[v if on else None for on,v in zip(checked[4:16],r['raw'])]
                assert group(r['pred'])==r['direct']
                items={}
                for i,y in enumerate(r['labels']):
                    if y is None:
                        continue
                    u,v=pair=obs['score'][4+i]
                    equal=highest([Q(a)+Q(b) for a,b in zip(u,v)])
                    assert equal==r['raw'][i]
                    triple=None
                    if i!=slot:
                        triple=''.join('1' if x==y else '0' for x in (prior['pred'][i],r['candidate'][i],r['pred'][i]))
                    items[str(i)]=dict(second=highest(u),fourth=highest(v),equal=equal,gold=y,
                                       interval=feasible(pair,y),triple=triple)
                rows[key]=dict(slot=slot,coverage=coverage,checked=checked,items=items,
                    matching=answers,original=r['answers'],direct=r['direct'],filtered=group(masked),gold=r['gold'])
                prior=r
    assert set(rows)==set(ref)
    return rows


def score(rows):
    layers=defaultdict(Counter)
    triples=defaultdict(Counter)
    routing=Counter()
    windows=defaultdict(list)
    blocked={}
    highest_unseen=-1
    lowest_seen=2
    for k,r in sorted(rows.items()):
        seed,cue,j,t=k.split('-')
        phase='teach' if int(t)<=12 else 'revise'
        slot=r['slot']
        for i,c in enumerate(r['coverage']):
            seen=str(i-4) in r['items']
            if seen:
                lowest_seen=min(lowest_seen,c)
            else:
                highest_unseen=max(highest_unseen,c)
            part='seen' if seen else 'target' if i<4 else 'future' if i<16 else 'old'
            routing[part]+=1
            routing[part+'Bad']+=int((c>.99)!=seen)
            routing[part+'After']+=int(r['checked'][i]!=seen)
        for a,b,c,d,g in zip(*(r[x] for x in ('original','matching','direct','filtered','gold')),strict=True):
            routing.update(answers=1,baseWrong=int(a!=g),afterWrong=int(b!=g),changed=int(a!=b),
                           beforeDiff=int(c!=a),afterDiff=int(d!=a),groupChange=int(c!=d))
        local=Counter()
        for pos,z in r['items'].items():
            i=int(pos)
            role='current' if i==slot else 'previous'
            g=z['gold']
            v=Counter(n=1,equal=int(z['equal']!=g),impossible=int(z['interval'] is None),
                      neither=int(z['second']!=g and z['fourth']!=g))
            for name in ('second','fourth'):
                v[name]=int(z[name]!=g)
                v[name+'Fixed']=int(z['equal']!=g==z[name])
                v[name+'Lost']=int(z['equal']==g!=z[name])
            for label in ('all',phase,seed,role,phase+'-'+role):
                layers[label].update(v)
                windows[label].append(z['interval'])
            if i!=slot:
                side='same' if i//6==slot//6 else 'other'
                for label in ('all',phase,side,phase+'-'+side):
                    triples[label][z['triple']]+=1
                local[z['triple']]+=1
        final=sum(n for code,n in local.items() if code[2]=='0')
        proposal=sum(n for code,n in local.items() if code[1]=='0')
        routing.update(bestPrior=min(final,proposal),actualPrior=final,candidatePrior=proposal)
        if local['010']:
            blocked[k]=dict(blocked=local['010'],saved=local['101'],proposal=proposal,actual=final,
                            candidateDamage=local['101']+local['100'],candidateRecovery=local['010']+local['011'])
    assert layers['all']['n']==4800 and sum(triples['all'].values())==4224
    assert routing['baseWrong']==307 and routing['beforeDiff']==34
    assert triples['all']['010']==22 and layers['all']['equal']==464
    possible={k:intersect(v) for k,v in windows.items()}
    gate=not routing['changed'] and not any(routing[k+'After'] for k in ('seen','future','target','old'))
    return dict(layers={k:dict(v) for k,v in layers.items()},triples={k:dict(v) for k,v in triples.items()},
                routing=dict(routing),blocked=blocked,fixedPossible=possible,keepGate=gate,
                minSeen=lowest_seen,maxUnseen=highest_unseen,thresholdPossible=highest_unseen<lowest_seen,
                tradeoff=sum(bool(v['saved']) for v in blocked.values()))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    start=time.perf_counter_ns()
    rows=analyze()
    doc=score(rows)
    duration=time.perf_counter_ns()-start
    if len(sys.argv)==1:
        root=HOME/'results'
        assert rows==read(root/'decisions.json.gz') and doc==read(root/'score.json')
        assert all(digest(root/k)==v for k,v in read(root/'records.json').items())
    else:
        root=Path(sys.argv[1])
        save(root,'score.json',doc)
        save(root,'decisions.json.gz',rows)
        save(root,'timing.json',dict(ns=duration))
    print('Checked 4800 taught responses',doc['keepGate'],doc['fixedPossible']['all'],doc['tradeoff'])
