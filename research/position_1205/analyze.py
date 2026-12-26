"""Read-only T1205 analysis. Training and inference are never imported."""
from pathlib import Path
from statistics import median
import argparse,gzip,json,math
from itertools import product

HERE=Path(__file__).resolve().parent
STORE=HERE/'results'
PREV=HERE.parent/'exclusion_1203/results'
ORDERS=('ABC','BAC','ACB','CAB','BCA','CBA')
CONDITIONS=tuple(f'{s}-{m}-c{c}' for s,m,c in product((282000,283000),('full','exclude'),(34,35)))


def read(path):
    data=path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix=='.gz' else data)


def top(x):
    assert len(x)==4 and all(map(math.isfinite,x))
    return x.index(max(x))


def token(j,cue):return [16+j//4,24+j%4,cue]


def permute(x,order):return [x['ABC'.index(k)] for k in order]


def compare(a,b):
    assert top(a)==top(b)
    return max(abs(x-y) for x,y in zip(a,b,strict=True))


def inspect(root,key,order):
    d=read(root/f'{key}-{order}/order.json.gz');source=read(PREV/key/'trace.json.gz')
    assert (d['key'],d['order'],d['shared'])==(key,order,source['shared'])
    old=[r for b in source['batches'] for r in b['rows']];cue=int(key[-2:]);errors=[];changed=0;test_shift=0
    assert len(d['errors'])==len(d['gaps'])==8 and max(d['gaps'])<=1e-4 and len(old)==64
    for i,(r,ref) in enumerate(zip(d['rows'],old,strict=True)):
        j=i//4;s=token(j,cue);assert r['support']==ref['question']==s and r['receipt']==ref['receipt']==i%4
        assert r['input']==permute(s,order) and r['initial']==ref['initial']!=r['updated']
        queries=[token(j^k,cue) for k in (8,2)]
        assert r['queries']==queries+[permute(q,order) for q in queries]
        assert len(r['pre'])==len(r['post'])==4
        changed+=top(r['first'])!=top(ref['prediction'])
        for k in (0,1):
            errors.append(compare(r['pre'][k],ref['frozen'][k+1]))
            test_shift+=top(r['pre'][k])!=top(r['pre'][k+2])
            if order=='ABC':
                assert r['updated']==ref['updated']
                errors.extend([compare(r['first'],ref['prediction']),compare(r['post'][k],ref['after'][k+1]),
                               compare(r['pre'][k],r['pre'][k+2]),compare(r['post'][k],r['post'][k+2])])
    assert max(errors)==max(d['errors'])<=1e-4
    layers={}
    for layer in ('2','4'):
        v=d['keys'][layer];w=d['dist'][layer];assert len(v)==16 and len(w['feedback'])==16
        assert all(len(z)==3 and all(len(x)==64 and all(map(math.isfinite,x)) for x in z) for z in v)
        assert all(len(x)==6 for x in w['feedback'])
        feedback=[z for row in w['feedback'] for z in row];assert all(math.isfinite(z) and z>=0 for z in feedback)
        info=dict(feedback=median(feedback))
        for attr,mask in [('A',8),('B',2)]:
            pairs=[(j,j^mask) for j in range(16) if j<j^mask]
            assert [tuple(row[:2]) for row in w[attr]]==pairs
            pos=[[math.dist(v[j][ix],v[k][ix]) for j,k in pairs] for ix in range(3)]
            prefix=max([0.]+[a for sub in pos[:order.index(attr)] for a in sub]);assert prefix<=1e-4,prefix
            written=[z for row in w[attr] for z in row[2:]]
            assert len(written)==32 and all(math.isfinite(x) and x>=0 for x in written)
            info[attr]=dict(positions=list(map(median,pos)),prefix=prefix,written=median(written))
        layers[layer]=info
    return d,dict(layers=layers,firstChanged=changed,queryChanged=test_shift,error=max(errors),keyGap=max(d['gaps']))


def counts(rows):
    result={}
    for mode in ('canonical','matched','offCanonical','offMatched','wrongCanonical','wrongMatched'):
        values=[v[mode] for v in rows]
        used=sum(r==v['receipt'] for v,(r,u) in zip(rows,values))
        copied=sum(u==v['receipt'] for v,(r,u) in zip(rows,values))
        result[mode]=dict(related=used,repeat=copied,selectivity=used-copied,
            joint=sum(r==v['receipt'] and u!=v['receipt'] for v,(r,u) in zip(rows,values)),
            different=sum(r!=u for r,u in values))
    return result


def paired(records,key,order,previous):
    seed,method,cue=key.split('-');c=int(cue[1:]);other=f'{seed}-{method}-c{69-c}'
    rows=[]
    for example in previous[int(seed)]['results'][str(c)][method]['cases']:
        y=example['receipt'];q=example['query'];out=dict(receipt=y,query=q,supports=example['supports'],held=example['held'])
        for k,key0,phase,offset in [('canonical',key,'post',0),('matched',key,'post',2),('offCanonical',key,'pre',0),
                                  ('offMatched',key,'pre',2),('wrongCanonical',other,'post',0),('wrongMatched',other,'post',2)]:
            answers=[]
            for x in example['supports']:
                j=(x[0]-16)*4+x[1]-24;r=records[key0,order]['rows'][j*4+y]
                i=0 if x[0]!=q[0] else 1
                assert r['queries'][i][:2]==q[:2] and r['support'][:2]==x[:2] and r['receipt']==y
                answers.append(top(r[phase][i+offset]))
            out[k]=answers
        assert out['offCanonical'][0]==out['offCanonical'][1]==example['frozen']
        assert out['offMatched'][0]==out['offMatched'][1]
        if order=='ABC':
            assert out['canonical']==out['matched']==[example['related'],example['other']]
            assert out['wrongCanonical']==out['wrongMatched']==example['wrong']
        rows.append(out)
    assert len(rows)==64 and sum(x['held'] for x in rows)==48
    return rows


def analyze(root=STORE):
    previous={r['seed']:r for r in read(PREV/'score.json')}
    records={};report={k:dict(orders={},criteria={}) for k in CONDITIONS}
    for key,order in product(CONDITIONS,ORDERS):
        data,meta=inspect(root,key,order);records[key,order]=data;report[key]['orders'][order]=meta
    for key in CONDITIONS:
        result=report[key];orders=result['orders']
        for order in ORDERS:
            examples=paired(records,key,order,previous)
            group=orders[order];group['cases']=examples
            for label,held in [('held',True),('trained',False)]:group[label]=counts([x for x in examples if x['held']==held])
            group['passes']=all(group['held'][mode]['joint']>=max(24,5+orders['ABC']['held'][mode]['joint'],5+group['held'][off]['joint'])
                                and group['held'][mode]['selectivity']>=15 for mode,off in [('canonical','offCanonical'),('matched','offMatched')])
        for layer,attr in product('24','AB'):
            metrics={}
            for end in 'ABC':
                ks=[orders[o]['layers'][layer][attr] for o in ORDERS if o.endswith(end)]
                metrics[end]=dict(key=median(x['positions'][2] for x in ks),written=median(x['written'] for x in ks))
            for k,floor in [('key',.01),('written',.001)]:
                new=metrics[attr][k];base=metrics['C'][k];metrics[k+'Pass']=new>=2*base and new-base>=floor
            result['criteria'][layer+attr]=metrics
    return report


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('root',nargs='?',type=Path,default=STORE)
    print(json.dumps(analyze(cli.parse_args().root),indent=2,allow_nan=False))
