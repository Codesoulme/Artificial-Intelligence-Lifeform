"""Independent check using integer-scaled line segments and original model scores."""
from collections import defaultdict,Counter
from itertools import product
from fractions import Fraction as Q
from pathlib import Path
import json
import gzip
import hashlib
import sys
ROOT=Path(__file__).resolve().parent


def read(p):
    return json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes())


def source(where,name):
    base=ROOT.parent/where/'results'
    assert hashlib.sha256((base/name).read_bytes()).hexdigest()==read(base/'records.json')[name]
    return read(base/name)


def interval(pair,y):
    den=max(v.as_integer_ratio()[1] for layer in pair for v in layer)
    u,v=[[int(x*den) for x in layer] for layer in pair]
    low,high=Q(0),Q(1)
    for j in set(range(4))-{y}:
        l=v[y]-v[j]
        h=u[y]-u[j]
        if max(l,h)<0:
            return None
        if min(l,h)<0:
            cross=Q(l,l-h)
            if h<0:
                high=min(high,cross)
            else:
                low=max(low,cross)
    def win(w):
        values=[w.numerator*a+(w.denominator-w.numerator)*b for a,b in zip(u,v)]
        return values.index(max(values))==y
    if low>high or not win((low+high)/2):
        return None
    return [str(low),win(low),str(high),win(high)]


def answer(bank):
    left={0,1,2,3}-set(bank)
    if len(bank)==3 and len(left)==1:
        return left.pop()


def audit(root):
    rows=read(root/'decisions.json.gz')
    s=read(root/'score.json')
    forms=source('pool_1264','fit.json')['curve']['24']
    masks={c:[k for k,n in enumerate(rec['loss']) if n==min(rec['loss'])] for c,rec in forms.items()}
    layers=defaultdict(Counter)
    triples=defaultdict(Counter)
    limits=defaultdict(list)
    blocked={}
    routing=Counter()
    bounds=[[],[]]
    tested=set()
    for seed,cue in product(('282000','283000'),(34,35)):
        doc=source('interleave_1265',f'{seed}-c{cue}.json.gz')
        tests=doc['questions']
        for j,episode in enumerate(doc['rows']):
            prev=[None]*12
            known={}
            for step,e in enumerate(episode['steps'],1):
                key=f'{seed}-{cue}-{j}-{step:02}'
                tested.add(key)
                r=rows[key]
                phase='revise' if step>12 else 'teach'
                slot=e['item']
                assert slot==r['slot']
                def pick(pair):
                    scores=list(map(sum,zip(*pair,strict=True)))
                    return scores.index(max(scores))
                cand={}
                if known:
                    cand=dict(zip(known,map(pick,e['diagnostic']['candidate']),strict=True))
                known[slot]=e['receipt']
                obs=e['read']
                route=[sum(x)>1.98 for x in obs['coverage']]
                assert r['coverage']==[(x+y)/2 for x,y in obs['coverage']]
                assert set(r['items'])==set(map(str,known))
                for i,on in enumerate(route):
                    gold=i-4 in known
                    bounds[int(gold)].append(r['coverage'][i])
                    part='old' if i>=16 else 'target' if i<4 else 'seen' if gold else 'future'
                    routing[part]+=1
                    routing[part+'Bad']+=on!=gold
                    assert r['checked'][i]==(on and gold)
                    routing[part+'After']+=r['checked'][i]!=gold
                pred=[pick(pair) if route[i+4] else None for i,pair in enumerate(obs['score'][4:16])]
                for side,q in enumerate(tests[:4]):
                    answers=set()
                    for mask in masks[str(q[2])]:
                        pool=[]
                        for i in known:
                            x=tests[i+4]
                            code=int(''.join(str(int(a==b)) for a,b in zip(x,q)),2)
                            if (mask>>code)&1 and pred[i] is not None:
                                pool.append(pred[i])
                        answers.add(answer(pool))
                    y=answers.pop() if len(answers)==1 else None
                    indices=range(3*side,3*side+3)
                    g=answer([known.get(i) for i in indices])
                    a=answer([pred[i] for i in indices])
                    f=answer([pred[i] for i in indices if i in known])
                    assert [r[k][side] for k in ('original','matching','direct','filtered','gold')]==[y,y,a,f,g]
                    routing.update(answers=1,baseWrong=int(g!=y),afterWrong=int(g!=y),beforeDiff=int(a!=y),
                                   afterDiff=int(f!=y),groupChange=int(a!=f))
                damaged=restored=lost=saved=final=trial=0
                for i,y in known.items():
                    pair=obs['score'][i+4]
                    p2,p4=[z.index(max(z)) for z in pair]
                    eq=pick(pair)
                    win=interval(pair,y)
                    role='current' if i==slot else 'previous'
                    code=None
                    if i!=slot:
                        a,b,c=prev[i]==y,cand[i]==y,pred[i]==y
                        code=f'{int(a)}{int(b)}{int(c)}'
                        side='same' if (slot<6)==(i<6) else 'other'
                        for name in ('all',side,phase,phase+'-'+side):
                            triples[name][code]+=1
                        lost+=not a and b and not c
                        saved+=a and not b and c
                        damaged+=a and not b
                        restored+=not a and b
                        final+=not c
                        trial+=not b
                    assert r['items'][str(i)]==dict(gold=y,second=p2,fourth=p4,equal=eq,interval=win,triple=code)
                    for name in ('all',seed,phase,role,phase+'-'+role):
                        v=layers[name]
                        v['n']+=1
                        v['equal']+=eq!=y
                        v['neither']+=y not in (p2,p4)
                        v['impossible']+=win is None
                        limits[name].append(win)
                        for layer,val in [('second',p2),('fourth',p4)]:
                            v[layer]+=val!=y
                            v[layer+'Fixed']+=val==y and eq!=y
                            v[layer+'Lost']+=val!=y and eq==y
                if lost:
                    blocked[key]=dict(blocked=lost,saved=saved,actual=final,proposal=trial,
                                      candidateDamage=damaged,candidateRecovery=restored)
                routing['bestPrior']+=min(final,trial)
                routing['actualPrior']+=final
                routing['candidatePrior']+=trial
                prev=pred
    assert tested==set(rows) and len(tested)==576
    assert routing==Counter(s['routing']) and blocked==s['blocked']
    assert sum(x['saved']>0 for x in blocked.values())==s['tradeoff']
    assert min(bounds[1])==s['minSeen'] and max(bounds[0])==s['maxUnseen']
    assert s['thresholdPossible']==(max(bounds[0])<min(bounds[1]))
    assert s['keepGate']==(not any(n for k,n in routing.items() if k.endswith('After')))
    for k in ('triples','layers'):
        obj=triples if k=='triples' else layers
        assert set(obj)==set(s[k])
        for group,v in obj.items():
            assert v==Counter(s[k][group])
    assert set(limits)==set(s['fixedPossible'])
    for k,spans in limits.items():
        possible=False
        if all(spans):
            x=(max(Q(a) for a,_,_,_ in spans)+min(Q(b) for _,_,b,_ in spans))/2
            possible=all((Q(a)<x or (l and Q(a)==x)) and (Q(b)>x or (r and Q(b)==x)) for a,l,b,r in spans)
        assert possible==s['fixedPossible'][k]
    print('Checked raw layer intervals, routing, three-way transitions and paired bounds.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
