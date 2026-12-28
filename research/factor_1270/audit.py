"""Scalar replay of the interventions from archived per-layer scores."""
from math import exp,log1p,isclose
from collections import Counter,defaultdict
from fractions import Fraction as F
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from reader_1269.audit import sample,load,source


def check_exact(w,report):
    a,b,c,d,e=map(F,w[-5:])
    u=a+3*(d+e)+max(F(0),b+c)
    v=a+3*d+5*e+max(F(0),b+c,2*b+4*c)
    assert report==dict(unique=str(u),conflict=str(v),difference=str(v-u),higher=u<v,
                        negativeLocal=b<0 and c<0,positiveSquares=e>0)


def compute(bag,w):
    xs={k:[0.]*4 for k in ('plain','gate','value','both')}
    mismatch=0
    for rel,(x,y) in bag:
        gate=1/(1+exp(-w[rel]))
        hard=float(gate>.5)
        mismatch+=hard!=(rel==3 or rel==13)
        u,v=(log1p(exp(t)) for t in w[16:18])
        logits=[u*a+v*b for a,b in zip(x,y)]
        top=logits.index(max(logits))
        mass=sum(map(exp,logits))
        for i,z in enumerate(logits):
            xs['plain'][i]+=gate*exp(z)/mass
            xs['gate'][i]+=hard*exp(z)/mass
        xs['value'][top]+=gate
        xs['both'][top]+=hard
    a,b,c,d,e=w[-5:]
    def head(v):
        common=a+d*sum(v)+e*sum(p*p for p in v)
        return [common+b*t+c*t*t for t in v]
    counts=list(map(int,xs['both']))
    absent=[i for i,n in enumerate(counts) if not n]
    tail=absent[0] if sum(counts)==3 and len(absent)==1 else None
    return {k:head(vals) for k,vals in xs.items()},counts,mismatch,tail


def audit(root):
    doc=load(root/'score.json')
    rows=load(root/'decisions.json.gz')
    fit=source('reader_1269','fit.json')
    seen=set()
    for split in ('train','test'):
        n=0
        counters=defaultdict(lambda:defaultdict(Counter))
        scores=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
        sizes=defaultdict(Counter)
        misses=Counter()
        for k,bag,gold,kind in sample(split=='train'):
            key=split+'-'+k
            assert key not in seen
            seen.add(key)
            n+=1
            assert rows[key]['kind']==kind and rows[key]['gold']==gold
            for name in ('joint1','joint2'):
                w=fit['models'][name]['weights']
                blocks,counts,mismatch,tail=compute(bag,w)
                rec=rows[key][name]
                assert rec['counts']==counts and rec['mismatch']==mismatch and rec['tail']==tail
                sizes[name][str(sum(counts))]+=1
                misses[name]+=mismatch
                correct={}
                for m in [*blocks,'tail']:
                    v=counters[name][m]
                    a=tail
                    if m!='tail':
                        z=blocks[m]
                        score=max(z)
                        winner=z.index(score)
                        assert rec[m]['first']==winner and isclose(rec[m]['high'],score,abs_tol=1e-10)
                        a=winner if score>0 else None
                        assert rec[m]['pred']==a
                        v['forcedWrong']+=gold is not None and winner!=gold
                        scores[name][m][kind].append((rec[m]['high'],key))
                    correct[m]=a==gold
                    v['right']+=correct[m]
                    v['n']+=1
                    v['fixed']+=correct[m] and not correct['plain']
                    v['lost']+=not correct[m] and correct['plain']
                    v[kind]+=1
                    if not correct[m]:
                        v['miss' if a is None else kind+'Wrong']+=1
        assert n==(1152 if split=='train' else 2560)
        for name in ('joint1','joint2'):
            check_exact(fit['models'][name]['weights'],doc[name]['exact'])
            current=doc[name][split]
            assert current['selected']==sizes[name] and current['mismatch']==misses[name]
            assert current['tooMany']==sum(v for k,v in sizes[name].items() if int(k)>3)
            for m,v in counters[name].items():
                data=dict(v)
                if m!='tail':
                    sets=scores[name][m]
                    a=sorted(sets['complete'])[0]
                    b=sorted(sets['conflict'])[-1]
                    c=sorted(sets['incomplete'])[-1]
                    data.update(minComplete=list(a),maxConflict=list(b),maxIncomplete=list(c),
                                separates=b[0]<a[0],allSeparate=b[0]<a[0] and c[0]<a[0])
                assert current['modes'][m]==data,(name,split,m)
            combo=current['modes']['both']
            assert current['located']==(not combo['forcedWrong'] and not combo['separates'] and
                                        counters[name]['tail']['right']==n)
    assert seen==set(rows)
    print('Checked changes, errors, threshold witnesses and exact signs independently.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
