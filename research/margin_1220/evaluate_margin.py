"""Read scores only. Three pairing regimes and non-adaptive controls."""
import json,math,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
CTX=HERE.parent/'context_1217/results'
sys.path.insert(0,str(HERE.parent/'cuepool_1210'))
from evaluate import probe,correct,group,compare,criteria,read,schedule
sys.path.insert(0,str(HERE.parent/'selfread_1215'))
from inspect_response import analyze


def exact(trace,steps,cue):
    trained={(s,q,y) for b in steps for s,q,y,_ in b[:2] if q[2]==cue}
    assert len(trained)==32
    pairs={}
    for batch in trace['batches']:
        for row in batch['rows']:
            s=tuple(row['question']);y=row['receipt']
            for q,z in zip(row['near'],row['post'],strict=True):
                if (s,tuple(q),y) not in trained:continue
                role='R' if q[cue-34]==s[cue-34] else 'U'
                v=pairs.setdefault((*q,y),{});assert role not in v
                delta=[math.exp(a-max(z)) for a in z]
                prob=delta[y]/sum(delta)
                v[role]=dict(source=s,answer=z.index(max(z)),loss=-math.log(prob if role=='R' else 1-prob))
    assert len(pairs)==16
    rows=[]
    for k,v in sorted(pairs.items()):
        y=k[-1];a=v['R']['answer']==y;b=v['U']['answer']==y
        rows.append(dict(key=k,**v,adopted=a,repeated=b,passed=a and not b))
    return dict(rows=rows,joint=sum(r['passed'] for r in rows),adopted=sum(r['adopted'] for r in rows),
                repeated=sum(r['repeated'] for r in rows),loss=[sum(r[k]['loss'] for r in rows)/16 for k in ('R','U')])


def evaluate(root):
    results={};gates=[]
    for s in (282000,283000):
        steps=schedule(s);seen={row[0][1] for row in steps}
        assert len(seen)==8
        identity=read(root/f'{s}-check/check.json')['identity']
        ref=read(CTX/'score.json')['results'][str(s)]['methods']['cue']
        methods={};both={}
        for m in ('original','margin'):
            log=read(root/f'{s}-{m}-s96/train.json');assert log['identity']==identity
            d={}
            for c in (34,35):
                if (root/'STOP').exists() or (HERE/'STOP').exists():raise SystemExit('STOP')
                data=read(root/f'{s}-{m}-c{c}/trace.json.gz')
                assert data['endpoint']==log['finish'][0]
                x=probe(root,s,m,c,dict(shared=identity['shared'],after=16,offlineDamage=0))
                assert x['metrics']['frozen']['joint']==0 and x['writes']==64 and x['bytes']==131072
                v={k:x[k] for k in ('cases','damage','answerChanges','bytes','writes','maxDiff')}
                v['exact']=exact(data,steps,c)
                _,signal=analyze(data,c,s,'after')
                v['risk']=signal['old'];v['invalid']=signal['invalid']
                d[str(c)]=v
            for c,j in [('34','35'),('35','34')]:d[c].update(group(d[c]['cases'],d[j]['cases'],seen))
            both[m]=sum(a['held'] and correct(a) and correct(b) for a,b in zip(d['34']['cases'],d['35']['cases'],strict=True))
            methods[m]=d
        for c,v in methods['margin'].items():
            v['comparisons']=dict(original=compare(v,methods['original'][c]),
                                  start=compare(json.loads(json.dumps(v)),ref[c]))
            v['gates']=dict(**criteria(v,0,both['margin']),exact=v['exact']['joint']>=8,risk=v['risk']<=51)
            gates.extend(v['gates'].values())
        results[str(s)]=dict(methods=methods,both=both)
    return dict(results=results,passed=all(gates))


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    print(json.dumps(evaluate(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'results'),sort_keys=True,allow_nan=False))
