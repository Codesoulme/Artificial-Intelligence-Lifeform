"""Independent check against T1231 receipts and class energies, including controls."""
from collections import Counter,defaultdict
import json,gzip,sys,math
from pathlib import Path
HERE=Path(__file__).resolve().parent


def read(p):
    return json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes())


def audit(dest):
    d=read(dest/'decisions.json.gz');report=read(dest/'score.json')
    assert d['modes']==['gap','always','hold','uniform','confidence']
    index={(r['seed'],r['first'],r['mode'],r['number']):r for r in d['rows']}
    assert len(index)==len(d['rows'])==288
    counts=defaultdict(Counter);both=Counter();visited=set()
    for file in sorted((HERE.parent/'variation_1231/results').glob('*/trace.json.gz')):
        if (HERE/'STOP').exists():raise SystemExit('STOP')
        tr=read(file)
        if tr['part']<0:continue
        for batch in tr['batches']:
            for n,record in enumerate(batch['rows']):
                key=str(tr['seed']),tr['cue'],batch['mode'],tr['part']+n
                assert key not in visited;visited.add(key)
                entry=index[key];cell='-'.join(map(str,key[:3]));steps=record['steps']
                assert steps[-1]['updated']==entry['state']
                labels={s['item']+2:s['receipt'] for s in steps}
                ys=[None,None]
                if key[2]=='unique':
                    for i,start in enumerate((2,5)):
                        ys[i],=set(range(4))-{labels[j] for j in range(start,start+3)}
                assert ys==entry['truth'] and [labels.get(i) for i in range(2,8)]==entry['labels']
                results=defaultdict(list)
                assert len(entry['events'])==28
                for pos,e in enumerate(entry['events']):
                    step,j=(1,pos) if pos<2 else (4,pos-2) if pos<4 else (6,pos-4)
                    assert (e['step'],e['j'])==(step,j)
                    s=steps[step-1];z=s['rank'][j];v=sorted(s['value'][j]);mass=math.fsum(v)
                    allowed=sum(s['fraction'][j])>.25 and sum(s['coverage'][j])<=1.98
                    assert allowed==e['eligible']
                    assert abs(e['gap']-((v[1]-v[0])/mass if mass else 0))<1e-12
                    separated=mass>0 and 8*(v[1]-v[0])>=mass
                    p=[1/sum(math.exp(x-y) for x in z) for y in z]
                    assert max(abs(a-b) for a,b in zip(e['p'],p,strict=True))<1e-12
                    ans=max(range(4),key=z.__getitem__);y=None
                    if step==1:sets=['blank'] if tr['tests'][j][2]!=tr['cue'] else []
                    elif step==4:sets=['prefix']
                    elif j>=8:sets=['old'];y=tr['tests'][j][1]-24
                    elif j in labels:sets=['taught'];y=labels[j]
                    elif j<2 and ys[j] is not None:sets=[cell,'unique','counterfactual'];y=ys[j]
                    else:sets=[cell,'uncertain']
                    for i,method in enumerate(d['modes']):
                        answer=not allowed or (separated,True,False,True,p[ans]>=.5)[i]
                        q=p if answer and (i!=3 or not allowed) else [.25]*4
                        assert e['answer'][i]==(ans if answer else None)
                        assert e['flat'][i]==(q==[.25]*4)
                        if 'unique' in sets:results[method].append(answer and ans==y)
                        for name in sets:
                            gold=None if name=='counterfactual' else y
                            c=counts[method,name];c['n']+=1;c['answered']+=answer;c['changed']+=not answer
                            c['correct']+=answer and ans==gold;c['eligible']+=allowed;c['confidence']+=max(q)
                            options=range(4) if gold is None else [gold]
                            c['brier']+=sum(sum((x-(k==target))**2 for k,x in enumerate(q)) for target in options)/len(options)
                for method,v in results.items():
                    assert len(v)==2
                    both[method,cell]+=all(v)
    assert visited==set(index) and len(counts)==95
    for method,doc in report.items():
        assert len(doc['cells'])==12 and len(doc['total'])==7
        for name,r in {**doc['cells'],**doc['total']}.items():
            c=counts[method,name]
            for field in ('brier','confidence'):c[field]/=c['n']
            if name.endswith('-unique'):c['both']=both[method,name]
            assert set(r)==set(c) and all(abs(c[k]-x)<1e-10 for k,x in r.items())
        known=[a for k,a in doc['cells'].items() if k.endswith('-unique')]
        unknown=[a for k,a in doc['cells'].items() if not k.endswith('-unique')]
        assert len(known)==4 and len(unknown)==8
        checks=dict(joint=min(a['both'] for a in known)>=22,
                    risk=max(a['answered']/a['n'] for a in unknown)<=.05,
                    brier=max(a['brier'] for a in unknown)<=.76,
                    prefix=counts[method,'prefix']['answered']<=28,
                    retain=not any(counts[method,k]['changed'] for k in ('old','taught')))
        assert doc['checks']==checks and doc['passed']==all(checks.values())
    print('Reconstructed 8,064 queries and verified all five policies in 95 groups')


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'results')
