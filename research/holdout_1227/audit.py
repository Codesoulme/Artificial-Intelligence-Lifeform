"""T1227 derived from T1225. Independent audit of paired decisions and posterior-weighted scoring."""
import sys,json,gzip,math
from pathlib import Path
from collections import Counter
from itertools import permutations,product
HERE=Path(__file__).resolve().parent


def first(v):
    return v.index(max(v))


def answer(r,j=0):
    v=r['value'][j]
    a,b=r['before'][j],r['after'][j]
    if sum(r['energy'][j])>.25:
        return first([x-y for x,y in zip(b,a)])
    if r['scope'][j]>.5 and any(v):return v.index(min(v))
    return first(a)


def audit(root,path):
    data=json.loads(path.read_bytes())
    assert len(data)==4
    for name,metrics in data.items():
        s,c=name.split('-')
        paths=[root/f'{s}-c{c}-p{p}/trace.json.gz' for p in (0,1,17,33,49)]
        tables={k:{} for k in ('same','disabled','normal','reverse')}
        for i,p in enumerate(paths):
            d=json.loads(gzip.decompress(p.read_bytes()))
            for b in d['batches']:
                k=b['mode']
                if not i and k=='normal':continue
                for row in b['rows']:
                    ys=row['labels']
                    tables[k][tuple(ys) if i else ys[0]]=row['steps']
        pairs={tuple(p['labels']):p for p in metrics['pairs']}
        assert len(pairs)==64
        hits=Counter();brier=0.;consistent=0
        for xs in product(range(4),repeat=3):
            r=tables['normal'][xs];st=r[2]
            z=st['rank'][0]
            choices=pairs[xs]['choices']
            assert [answer(row) for row in r]==[choices[k] for k in ('one','two','three')]
            assert choices['three']==first(z) and choices['native']==first(st['after'][0])
            assert choices['reverse']==answer(tables['reverse'][xs][-1])
            assert choices['wrong']==answer(tables['normal'][tuple((i+1)%4 for i in xs)][-1])
            for k in ('same','disabled'):assert choices[k]==answer(tables[k][xs[0]][-1])
            consistent+=choices['reverse']==choices['three']
            # The joint measure is uniform weight 3 plus 26 on every permutation.
            weights=[3]*4
            for perm in permutations(range(4)):
                if perm[:3]==xs:weights[perm[3]]+=26
            for key,pred in choices.items():hits[key]+=weights[pred]
            exp=[math.exp(x) for x in z];prob=[x/sum(exp) for x in exp]
            brier+=sum(weights)*(1+sum(x*x for x in prob))-2*sum(x*y for x,y in zip(prob,weights))
        m=metrics['groups']['balanced']
        assert hits==m['hits'] and consistent==metrics['consistent'] and abs(brier-m['brier'])<1e-8
        ok=hits['three']-max(hits[k] for k in ('one','same','wrong','disabled','native'))>=140
        ok=ok and brier<1044 and consistent>=58
        for k in ('normal','reverse'):
            recall=[0,0,0];cross=old=lost=0
            for xs,steps in tables[k].items():
                row=steps[-1];empty=tables['disabled'][xs[0]][-1]
                for j,y in enumerate(xs):recall[j]+=answer(row,j+1)==y
                cross+=answer(row,4)!=answer(empty,4)
                for j in range(5,21):
                    a=answer(row,j);b=answer(empty,j)
                    old+=a!=b;lost+=b==(j-5)%4 and a!=b
            d=metrics['damage'][k]
            assert (recall,cross,old,lost)==(d['recall'],d['cross'],d['old'],d['lost'])
            ok=ok and min(recall)>=58 and not cross+old
        for mode in ('normal','reverse','one','same'):
            short=mode in ('one','same')
            arms=tables['same' if short else mode]
            counts=[]
            for threshold in (1/8,1/2):
                seen=[0]*(1 if short else 3)
                errors=[0,0,0,0]
                for key,tr in arms.items():
                    st=tr[0 if mode=='one' else 2]
                    ys=[key] if short else key
                    for j,(a,b) in enumerate(st['energy']):
                        enabled=(a+b)/2>threshold
                        z=st['before'][j]
                        if enabled:
                            pred=first([u-v for u,v in zip(st['after'][j],z)])
                        elif st['scope'][j]>.5 and any(st['value'][j]):
                            pred=first([-u for u in st['value'][j]])
                        else:pred=first(z)
                        if j in range(1,len(ys)+1):seen[j-1]+=pred==ys[j-1]
                        else:
                            errors[0 if j<4 else 1 if j==4 else 2]+=enabled
                            if j>=4:errors[3]+=pred!=first(z)
                u=metrics['gates'][str(threshold)][mode]
                assert u['recall']==seen and errors==[u[k] for k in ('unseen','cross','old','changed')]
                if threshold==1/8:ok=ok and not any(errors) and (not short or seen==[4])
                counts.append(sum(seen))
            if not short:ok=ok and counts[0]-counts[1]>=20
        assert ok==metrics['passed']
    print('Verified paired choices, posterior, retention and decision for',len(data),'conditions')


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    if len(sys.argv)==1:audit(HERE/'results',HERE/'results/score.json')
    else:audit(*map(Path,sys.argv[1:]))
