"""Reconstruct T1231 first, then evaluate alternate answers on the same state."""
from pathlib import Path
import json,runpy,sys,math
HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'variation_1231'
prev=runpy.run_path(str(PREV/'score.py'))
load,digest,winner=(prev[k] for k in ('load','digest','winner'))
ARMS=('direct','whiten','full','layer2','layer4','shifted','original','native')


def decode(row):
    s=row['steps'][-1];z=row['scores32']
    a={k:[] for k in ARMS};active=[]
    for j in range(24):
        enabled=sum(s['energy'][j])>.25
        assert enabled==(sum(s['fraction'][j])>.25 and sum(s['coverage'][j])>1.98)
        active.append(enabled)
        scores={}
        for k in ('direct','whiten','full'):
            x,y=z[k][j]
            assert all(math.isfinite(v) and abs(v)<=1+1e-10 for v in x+y)
            scores[k]=[(u+v)/2 for u,v in zip(x,y,strict=True)]
        scores.update(layer2=z['direct'][j][0],layer4=z['direct'][j][1],
                      shifted=scores['direct'][-1:]+scores['direct'][:-1],
                      original=s['rank'][j],native=s['after'][j])
        original=winner(s['rank'][j])
        for k,values in scores.items():a[k].append(winner(values) if enabled else original)
    return a,active


def measure(rows):
    out={};taught=[i for i,y in enumerate(rows[0]['labels']) if y is not None]
    for k in ARMS:
        rec=[0]*len(taught);rescued=added=novel=old=wrong=0
        for r in rows:
            z=r['choices'][k];base=r['choices']['original']
            for i,j in enumerate(taught):
                y=r['labels'][j];ok=z[2+j]==y;before=base[2+j]==y
                rec[i]+=ok;rescued+=ok and not before;added+=before and not ok
                wrong+=not before
            novel+=sum(z[j]!=base[j] for j in range(8) if j-2 not in taught)
            old+=sum(x!=y for x,y in zip(z[8:],base[8:]))
        out[k]=dict(recall=rec,right=sum(rec),rescued=rescued,added=added,priorWrong=wrong,
                    unseenChanged=novel,oldChanged=old)
    return out


def evaluate(root):
    records=load(PREV/'results/records.json')
    assert digest(PREV/'results/score.json')==records['score.json']
    ref=load(PREV/'results/score.json')
    # The additional field is never used by the predecessor's scorer.
    assert json.loads(json.dumps(prev['evaluate'](root)))==ref
    results={};allrows=[];checked=0
    for seed,d in ref.items():
        index={(r['first'],r['mode'],r['number']):r for r in d['cases']}
        rows=[];meta=None;gap=0.
        files=sorted(root.glob(seed+'-c*-p*/trace.json.gz'));assert len(files)==7
        for f in files:
            key=f.relative_to(root).as_posix();old=PREV/'results'/key
            assert digest(old)==records[key]
            a=load(f);b=load(old);assert a.pop('keygap')<=1e-6;extra=a.pop('extra');gap=max(gap,a.pop('gap32'))
            if meta is None:meta=extra
            assert meta==extra and gap<=1e-6
            for batch in a['batches']:
                for i,r in enumerate(batch['rows']):
                    arm,active=decode(r);del r['scores32'];checked+=len(r['steps'])
                    if a['part']==-1:continue
                    number=a['part']+i;mode=batch['mode'];cue=a['cue']
                    v=index[cue,mode,number]
                    assert arm['original'][:8]==[p['candidate'] for p in v['pred']]
                    assert v['state']==r['steps'][-1]['updated']
                    rows.append(dict(first=cue,mode=mode,number=number,labels=v['labels'],state=v['state'],
                                     choices=arm,active=active))
            assert a==b,key
        assert len(rows)==144
        groups={}
        for cue in (34,35):
            for mode in ('unique','duplicate','replay'):
                subset=[r for r in rows if r['first']==cue and r['mode']==mode]
                assert len(subset)==24
                groups[f'{cue}-{mode}']=measure(subset)
        results[seed]=dict(extra=meta,maxGap=gap,groups=groups,rows=rows)
        allrows.extend(rows)
    assert checked==1920
    overall={}
    for k in ARMS:
        counts=[g[k] for d in results.values() for g in d['groups'].values()]
        totals={field:sum(c[field] for c in counts) for field in counts[0] if field!='recall'}
        totals['worst']=min(min(c['recall']) for c in counts)
        assert totals['priorWrong']==24 and totals['right']==1512+totals['rescued']-totals['added']
        overall[k]=totals
    for k,a in overall.items():
        a['checks']=dict(recovery=a['rescued']>=18,damage=a['added']<=3,position=a['worst']>=22,
                    control=a['right']-overall['shifted']['right']>=768,protected=a['unseenChanged']==a['oldChanged']==0)
    return dict(seeds=results,steps=checked,overall=overall,passed=all(overall['direct']['checks'].values()))


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    root=Path(sys.argv[2]) if len(sys.argv)>1 else HERE/'results'
    if len(sys.argv)==1:
        for k,v in load(root/'records.json').items():assert digest(root/k)==v,k
    doc=evaluate(root)
    if len(sys.argv)==1:assert doc==load(root/'score.json')
    else:
        dest=Path(sys.argv[1]);dest.mkdir()
        (dest/'score.json').write_bytes((json.dumps(doc,sort_keys=True,indent=2)+'\n').encode())
    print('Verified',doc['steps'],'steps. Direct passed',doc['passed'])
