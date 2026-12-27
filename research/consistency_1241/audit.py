"""Independently derive receipts, vetoes and all counts from the source streams."""
from pathlib import Path
from collections import defaultdict
import json, gzip, sys

HERE = Path(__file__).resolve().parent


def load(p):
    return json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes())


def audit(out):
    rows = load(out/'decisions.json.gz'); report = load(out/'score.json')
    groups = defaultdict(list); seen = set()
    for folder in ('residual_1232','mixed_1234'):
        src = HERE.parent/folder/'results'
        for path in sorted(src.glob('*/trace.json.gz')):
            if '-p0' in path.parent.name:continue
            data = load(path); f = folder[-4:]; tag = f"{f}-{data['seed']}-{data['cue']}"
            for batch in data['batches']:
                for n,r in enumerate(batch['rows'],data['part']):
                    step = r['steps'][-1]; m = batch['mode']; bank = {}
                    for a in r['steps']:
                        x = tuple(data['items'][a['item']]); y = a['receipt']
                        assert bank.setdefault(x,y)==y
                    results = []
                    for j in range(2):
                        name = f'{tag}-{m}-{n:02}-{34+j}'
                        assert name not in seen; seen.add(name)
                        v = rows[name]; results.append(v)
                        assert v['state']==step['updated']
                        ix = range(2+3*j,5+3*j)
                        labels = [bank.get(tuple(data['tests'][i])) for i in ix]
                        assert labels==v['labels']
                        for i,x in zip(ix,labels):
                            assert data['tests'][i][2]==34+j
                            assert (sum(step['energy'][i])>.25)==(x is not None)
                        assert step['scope'][j] and not sum(step['energy'][j])
                        raw = step['rank'][j].index(max(step['rank'][j])); assert raw==v['raw']
                        assert v['ready']==(None not in labels)
                        kind = 'repeat' if not v['ready'] else 'conflict' if labels[0]==labels[2] else 'complete'
                        assert v['condition']==kind
                        decoded = {}
                        for k in ['direct','whiten','delta']:
                            def read_one(i):
                                if not sum(step['energy'][i]):return None
                                if k=='delta':return max(range(4),key=step['rank'][i].__getitem__)
                                a,b=r['scores32'][k][i]
                                return max(range(4),key=lambda t:a[t]+b[t])
                            decoded[k]=list(map(read_one,ix))
                        decoded['shift']=[None if a is None else (a+1)%4 for a in decoded['whiten']]
                        assert v['decoded']==decoded
                        def different(x): return x[0]!=x[1] and x[1]!=x[2] and x[0]!=x[2]
                        assert different(decoded['whiten'])==v['unique']
                        expected = {k:raw if different(xs) and v['ready'] else None for k,xs in decoded.items()}
                        expected['coverage'] = raw if v['ready'] else None
                        expected['table'] = 6-sum(labels) if kind=='complete' else None
                        assert {k:a for k,a in v['answers'].items() if k!='swap'}==expected
                        for g in ['all',tag,f]+(['cross'] if m in ('UD','DU') else []):groups[g].append(v)
                    for a,b in (results,results[::-1]):
                        assert a['answers']['swap']==(a['raw'] if a['ready'] and b['unique'] else None)
    assert len(seen)==1152 and seen==set(rows) and set(groups)==set(report['cells'])
    assert len(groups['cross'])==384 and len(groups)==12
    checks={}
    for g,items in groups.items():
        table = report['cells'][g]
        assert table.keys()==items[0]['answers'].keys()
        for k,stats in table.items():
            def subset(kind):return [r for r in items if r['condition']==kind]
            u,d,p = map(subset,('complete','conflict','repeat'))
            issued = lambda a:sum(r['answers'][k] is not None for r in a)
            hits = sum(r['answers'][k]==r['answers']['table'] for r in u)
            pairs = [(x,y) for r in items if k in r['decoded'] for x,y in zip(r['labels'],r['decoded'][k]) if x is not None]
            assert stats==dict(complete=len(u),conflict=len(d),repeat=len(p),right=hits,
                held=len(u)-issued(u),leak=issued(d),early=issued(p),read=len(pairs),
                wrongRead=sum(x!=y for x,y in pairs),handled=hits+len(d)+len(p)-issued(d)-issued(p))
        checks[g]=all(r['answers']['whiten']==r['answers']['table'] and r['decoded']['whiten']==r['labels'] for r in items)
    checks['paired'] = report['cells']['cross']['whiten']['handled']-report['cells']['cross']['swap']['handled']>=288
    assert report['checks']==checks and report['passed']==all(checks.values())
    print('Verified 1152 decisions per method, both batches and mixed-task swap')


if __name__=='__main__':
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'results')
