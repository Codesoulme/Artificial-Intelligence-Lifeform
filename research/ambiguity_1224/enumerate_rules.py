"""Exact limits from visible non-target feedback, using T1223 states as anchors."""
from pathlib import Path
from itertools import product
from fractions import Fraction as F
from collections import defaultdict
import gzip,hashlib,json,sys

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'scope_1223'/'results'
WEIGHTS={'balanced':(29,3),'uniform':(1,1),'unique':(1,0),'repeated':(0,1)}
A=range(4)


def stop():
    if any((d/'STOP').exists() for d in (HERE,HERE/'results',OLD,OLD.parent,HERE.parent)):
        raise SystemExit('STOP')


def encode(f):
    if f is None:return None
    return [f.numerator,f.denominator]


def anchors():
    logs=json.loads((OLD/'records.json').read_bytes())
    score=json.loads((OLD/'score.json').read_bytes())
    result=[]
    for seed in (282000,283000):
        for cue in (34,35):
            stop()
            k=f'{seed}-cue-c{cue}/trace.json.gz'
            raw=(OLD/k).read_bytes()
            assert hashlib.sha256(raw).hexdigest()==logs[k]
            doc=json.loads(gzip.decompress(raw))
            assert doc['identity']['seed']==seed and doc['cue']==cue
            rows={(tuple(r['question']),r['receipt']):r for b in doc['batches'] for r in b['rows']}
            assert len(rows)==64
            cases=score['groups'][str(seed)]['runs']['cue'][str(cue)]['cases']
            for item in cases:
                if item['kind']!='held':continue
                q=item['query'];y=item['receipt'];src=item['no']['source']
                r=rows[tuple(src),y];i=r['queries'].index(q)
                assert i==cue-33 and r['mask'][i]==y and r['initial']!=r['updated']
                assert all(item['no'][m]==r[m][i] for m in ('forced','scoped','native','selective','mask'))
                axis=cue-34;start=src[axis]%4;target=q[axis]%4
                assert src[axis]!=q[axis] and src[1-axis]==q[1-axis] and start^target==2
                order=[start,*sorted(set(A)-{start,target}),target]
                result.append(dict(seed=seed,source=src,query=q,y=y,order=order,initial=r['initial'],
                    updated=r['updated'],first=r['first'],mask=r['mask'][i],scoped=r['scoped'][i],
                    off=r['forced'][i],native=r['native'][i]))
    assert len(result)==192
    return sorted(result,key=lambda r:(r['seed'],r['query'],r['y']))


def prefixes(order,repeat=False):
    groups=defaultdict(list)
    for table in product(A,repeat=4):
        w=tuple(table[i] for i in order)
        for n in (1,2,3):
            visible=w[:1]*n if repeat else w[:n]
            groups[visible].append(w)
    out=[]
    for prefix,worlds in sorted(groups.items(),key=lambda x:(len(x[0]),x[0])):
        labels=[[0]*4 for _ in range(2)]
        positive=negative=None
        for w in sorted(worlds):
            dup=len(set(w))<4
            labels[int(dup)][w[-1]]+=1
            if w[-1]==prefix[0] and positive is None:positive=list(w)
            if w[-1]!=prefix[0] and (negative is None or len(set(negative))<4 and not dup):
                negative=list(w)
        assert positive and negative
        out.append(dict(observed=list(prefix),unique=labels[0],repeated=labels[1],
                        sameWitness=positive,otherWitness=negative))
    return out


def analyze(rows,weights,sameInput=False):
    count=family=correct=proved=undecided=0
    buckets=[]
    methods={k:[0,0] for k in ('always','untilRepeat','risk05','never')}
    for r in rows:
        x=r['observed'];u,v=weights
        t=[u*a+v*b for a,b in zip(r['unique'],r['repeated'],strict=True)]
        mass=sum(t)
        if not mass:continue
        ban=t[x[0]]
        family+=max(u*sum(r['unique']),v*sum(r['repeated']))
        correct+=max(t);count+=mass
        proved+=mass*(ban==0)
        undecided+=mass*(0<u*sum(r['unique'])<mass)
        buckets.append((F(ban,mass),mass))
        for name,allow in [('always',True),('untilRepeat',sameInput or len(set(x))==len(x)),('risk05',20*ban<=mass)]:
            if allow:
                methods[name][0]+=mass;methods[name][1]+=ban
    assert count==24*weights[0]+232*weights[1]
    left=F(count,2);cost=F(0)
    for rate,size in sorted(buckets):
        take=min(size,left);cost+=rate*take;left-=take
        if not left:break
    assert left==0
    decisions={k:dict(coverage=encode(F(n,count)),risk=encode(F(b,n)) if n else None,
                      totalError=encode(F(b,count))) for k,(n,b) in methods.items()}
    return dict(weight=count,family=encode(F(family,count)),target=encode(F(correct,count)),
        guaranteed=encode(F(proved,count)),ambiguousFamily=encode(F(undecided,count)),
        bestHalf=encode(2*cost/count),policies=decisions)


def replay(items,weights):
    p,q=weights;counts=defaultdict(int)
    for r in items:
        x=r['order']
        for table in product(A,repeat=4):
            if table[x[0]]!=r['y']:continue
            y=table[x[-1]];w=p if len(set(table))==4 else q
            counts['total']+=w
            for label in ('scoped','off','native','mask'):counts[label]+=w*(r[label]==y)
    return dict(counts)


def run():
    items=anchors()
    base=prefixes([0,1,2,3])
    orders={tuple(r['order']) for r in items}
    for a,b,c,d in sorted(orders):
        stop()
        assert prefixes((a,b,c,d))==prefixes((a,c,b,d))==base
    repeated=prefixes((0,1,2,3),True)
    stats={}
    for name,w in WEIGHTS.items():
        stop()
        levels=[analyze([r for r in base if len(r['observed'])==k],w) for k in (1,2,3)]
        control=[analyze([r for r in repeated if len(r['observed'])==k],w,sameInput=True) for k in (1,2,3)]
        # Reobserving the same attribute is not a collision across distinct attributes.
        assert control==[levels[0]]*3
        stats[name]=dict(distinct=levels,reask=control,replay=replay(items,w))
    levels=stats['balanced']['distinct']
    gate=dict(exclude=any(F(*r['bestHalf'])<=F(1,20) for r in levels),
              prediction=F(*levels[-1]['target'])-F(*levels[0]['target'])>=F(1,10))
    return dict(anchors=items,prefixes=base,summary=dict(results=stats,decision=gate))


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    result=run()
    dest=Path(sys.argv[1]) if len(sys.argv)>1 else None
    if dest:dest.mkdir()
    for name,obj in result.items():
        data=(json.dumps(obj,sort_keys=True,allow_nan=False,indent=2)+'\n').encode()
        if dest:(dest/(name+'.json')).write_bytes(data)
        else:assert json.loads((HERE/'results'/(name+'.json')).read_bytes())==obj
    print('Enumerated',len(result['prefixes']),'prefixes.',result['summary']['decision'])
