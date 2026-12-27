"""Audit paired comparisons and individual choices from T1242 cosine scores."""
from pathlib import Path
from collections import defaultdict
import gzip,json,sys
HERE=Path(__file__).resolve().parent


def read(p):return json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes())


def top(x):
    order=sorted(range(len(x)),key=x.__getitem__)
    return order[-1] if x[order[-1]]>x[order[-2]] else None


def audit(out):
    doc=read(out/'score.json'); rows=read(out/'decisions.json.gz'); groups=defaultdict(list)
    for seed in (282000,283000):
        for cue in (34,35):
            source=read(HERE.parent/f'amend_1242/results/{seed}-c{cue}.json.gz')
            for n,r in enumerate(source['rows']):
                tag=f'{seed}-{cue}'; a=rows[f'{tag}-{n:02}']; i=3*(n%2)+(n//2)%3
                assert i==a['pos']==r['steps'][6]['item']
                old={s['item']:s['receipt'] for s in r['steps'][:6]}[i]; new=r['steps'][6]['receipt']
                assert a['old']==old!=new==a['new']
                assert set(a['tests'])=={'disabled','absolute','mean','layer2','layer4','reverse','rise'}
                for k,v in a['tests'].items():
                    preds=[]; strengths=[]
                    for j in range(2,8):
                        p,q=r['before']['score'][j],r['after']['score'][j]
                        vals=[]
                        for y in range(4):
                            def level(z):
                                if k.startswith('layer'):return z[int(k[-1])//2-1][y]
                                return sum(w[y] for w in z)*.5
                            delta=level(q)-level(p)
                            vals.append({'disabled':0.,'absolute':level(q),'reverse':-delta}.get(k,delta))
                        preds.append(top(vals)); strengths.append(sorted(vals)[-1] if k=='rise' else sum(x*x for x in vals))
                    assert v['predicted']==preds and v['strength']==strengths
                    assert v['index']==(None if k=='absolute' else top(strengths))
                for g in ('all',tag,'changed' if a['tests']['absolute']['predicted'][i]==new else 'stale'):groups[g].append(a)
    assert len(rows)==96 and len(groups['stale'])==71 and set(groups)==set(doc['cells'])
    for g,items in groups.items():
        for k in items[0]['tests']:
            v=[(a['pos'],a['new'],a['tests'][k]) for a in items]
            d=[t['strength'][i]-x for i,y,t in v for j,x in enumerate(t['strength']) if j!=i]
            z=dict(n=len(v),wins=sum(x>0 for x in d),ties=d.count(0),worst=min(d),
                echo=sum(t['predicted'].count(y)-(t['predicted'][i]==y) for i,y,t in v),
                located=sum(t['index']==i for i,y,t in v),new=sum(t['predicted'][i]==y for i,y,t in v),
                joint=sum((t['index'],t['predicted'][i])==(i,y) for i,y,t in v),
                reported=len(v)-sum(t['index'] is None and t['predicted']==[None]*6 for i,y,t in v))
            assert doc['cells'][g][k]==z
    strata=[x['mean'] for g,x in doc['cells'].items() if len(groups[g])==24]; assert len(strata)==4
    checks=dict(joint=min(x['joint'] for x in strata)>21,disabled=doc['cells']['all']['disabled']['reported']==0,
                known=min(x['new'] for x in strata)>21 and doc['cells']['stale']['mean']['new']>=64)
    assert doc['checks']==checks and doc['passed']==all(checks.values())
    print('Verified 96 amendments, seven readouts and 480 paired comparisons each')


if __name__=='__main__':audit(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'results')
