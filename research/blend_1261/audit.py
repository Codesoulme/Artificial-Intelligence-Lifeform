"""Independent recomputation of training margins, rankings and interval witnesses."""
from collections import Counter,defaultdict
from fractions import Fraction as Q
from pathlib import Path
import json,gzip,sys

HERE=Path(__file__).resolve().parent


def read(path):
    data=path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix=='.gz' else data)


def source(folder,file):
    return read(HERE.parent/folder/'results'/file)


def verify_fit(report):
    margins=[1e6]*101
    n=0
    for seed in (282000,283000):
        for cue in (34,35):
            raw=source('stream_1248',f'{seed}-c{cue}-clear.json.gz')
            for example in raw['rows']:
                known=[None]*6
                for e in example['steps']:
                    known[e['item']]=e['receipt']
                    for j,y in enumerate(known):
                        if y is None:
                            continue
                        n+=1
                        a,b=e['read']['score'][j+2]
                        for k in range(4):
                            if y==k:
                                continue
                            x=a[y]-a[k]
                            z=b[y]-b[k]
                            for i in range(101):
                                m=(x*i+z*(100-i))/100
                                if m<margins[i]:
                                    margins[i]=m
    assert n==2592
    assert all(abs(a-b)<1e-13 for a,b in zip(margins,report['gaps'],strict=True))
    p=sorted(range(101),key=lambda i:(-margins[i],abs(50-i),i))[0]
    assert report['weights']==dict(equal=50,mix=p,second=100,fourth=0,reverse=100-p)


def audit(out):
    doc=read(out/'score.json')
    weights=read(out/'weights.json')
    assert doc['weights']==weights
    verify_fit(doc)
    records=read(out/'decisions.json.gz')
    ref=source('trigger_1257','decisions.json.gz')
    assert set(ref)==set(records) and len(records)==3456
    totals=defaultdict(Counter)
    failures=defaultdict(set)
    bounds=[[(Q(0),False,None)],[(Q(1),False,None)]]
    impossible=[]
    differences={}
    for tag in ('aa','ab','ba','bb'):
        for seed in (282000,283000):
            for cue in (34,35):
                stem=f'{seed}-c{cue}-'
                base=source(dict(aa='successive_1250',bb='shift_1254').get(tag,'cross_1255'),
                            stem+('clear' if tag[0]==tag[1] else tag)+'.json.gz')
                updated=source('trigger_1257',stem+tag+'-when.json.gz') if ref[f'{tag}-{seed}-{cue}-00-1']['live'] else base
                for n,example in enumerate(base['rows']):
                    bank=[None]*6
                    dates=[None]*6
                    changed=[]
                    for t,event in enumerate(example['steps'][:6]+updated['rows'][n]['steps'][6:],1):
                        key=f'{tag}-{seed}-{cue}-{n:02}-{t}'
                        slot=event['item']
                        bank[slot]=event['receipt']
                        dates[slot]=t
                        view=event['read']
                        control=ref[key]['arms']['when']
                        assert view['state']==control['state']
                        assert control['active']==[False]*2+[x is not None for x in bank]+[False]*16
                        assert control['protected'][6:]==list(range(4))*4
                        r=records[key]
                        assert r['labels']==bank and r['last']==dates and r['slot']==slot
                        assert r['prior']==changed and view['score'][2:8]==r['scores']
                        if t>6:
                            changed.append(slot)
                        preds={m:[None]*6 for m in weights}
                        for j,y in enumerate(bank):
                            if y is None:
                                continue
                            a,b=[[Q(v) for v in layer] for layer in r['scores'][j]]
                            for rival in range(4):
                                if y==rival:
                                    continue
                                x,z=a[y]-a[rival],b[y]-b[rival]
                                point=f'{key}/{j}/{rival}'
                                if max(x,z)<0 or (max(x,z)==0 and rival<y):
                                    impossible.append(point)
                                if x!=z:
                                    bounds[int(z>x)].append((z/(z-x),rival<y,point))
                            for m,p in weights.items():
                                scores=[p*(x-z)+100*z for x,z in zip(a,b,strict=True)]
                                preds[m][j]=scores.index(max(scores))
                        goals=[]
                        for s in (0,3):
                            side=bank[s:s+3]
                            kind='early' if None in side else 'conflict' if len(set(side))<3 else 'complete'
                            goals.append(dict(kind=kind,gold=6-sum(side) if kind=='complete' else None))
                        assert r['table']==goals
                        bad={}
                        for m,values in preds.items():
                            answers=[]
                            for s in (0,3):
                                missing=set(range(4))-set(values[s:s+3])
                                answers.append(missing.pop() if len(missing)==1 else None)
                            assert r['arms'][m]==dict(pred=values,targets=answers)
                            bad[m]={f'item{i}' for i in range(6) if values[i]!=bank[i]}
                            bad[m].update(f'target{i}' for i in range(2) if answers[i]!=goals[i]['gold'])
                        for m,errors in bad.items():
                            c=Counter(steps=1,read=sum(y is not None for y in bank),revised=len(r['prior']))
                            c['prior']=c['read']-1
                            c['fixed']=len(bad['equal']-errors)
                            c['lost']=len(errors-bad['equal'])
                            for x in goals:
                                c[x['kind']]+=1
                            for error in errors:
                                i=int(error[-1])
                                if error.startswith('target'):
                                    c['miss' if r['arms'][m]['targets'][i] is None else goals[i]['kind']+'Err']+=1
                                else:
                                    c['last' if i==slot else 'priorErr']+=1
                                    c['forgot']+=int(i in r['prior'])
                            for g in (tag,'all'):
                                name=g+'-'+m
                                totals[name].update(c)
                                if errors:
                                    failures[name].add(key[:-2])
                            if errors or bad['equal']:
                                differences.setdefault(key,{})[m]=sorted(errors)
    assert differences==doc['differences']
    for name,c in totals.items():
        c['perfect']=(384 if name.startswith('all-') else 96)-len(failures[name])
        assert Counter(doc['groups'][name])==c,name
    lo=max(bounds[0],key=lambda r:(r[0],r[1]))
    hi=min(bounds[1],key=lambda r:(r[0],not r[1]))
    valid=not impossible and (lo[0]<hi[0] or (lo[0]==hi[0] and not lo[1] and not hi[1]))
    assert doc['interval']==dict(endpoints=[str(lo[0]),str(hi[0])],strict=[lo[1],hi[1]],
                                 witness=[lo[2],hi[2]],impossible=impossible,feasible=valid)
    assert doc['passes']==(not failures['all-mix'] and totals['all-mix']['fixed']==9)
    print('Verified fitted weights, exact bounds and all five decisions at each step.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'results')
