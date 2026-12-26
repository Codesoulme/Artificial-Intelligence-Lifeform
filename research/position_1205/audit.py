"""Independent reconstruction from native logits, keys, distances and training logs."""
import argparse,gzip,json,math
from hashlib import sha256
from itertools import permutations
from pathlib import Path
from statistics import median

HERE=Path(__file__).resolve().parent
STORE=HERE/'results'
OLD=HERE.parent/'exclusion_1203/results'
ORDERS={''.join(p) for p in permutations('ABC')}


def read(p):
    b=p.read_bytes()
    return json.loads(gzip.decompress(b) if p.suffix=='.gz' else b)


def equal(a,b):
    if type(a) is dict:
        assert set(a)==set(b)
        for k in a:equal(a[k],b[k])
    elif type(a) is list:
        assert len(a)==len(b)
        for u,v in zip(a,b):equal(u,v)
    elif type(a) is float:assert math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-10)
    else:assert a==b


def best(x):
    assert len(x)==4 and all(map(math.isfinite,x))
    return max(range(4),key=x.__getitem__)


def difference(x,z):
    assert best(x)==best(z)
    return max(abs(i-j) for i,j in zip(x,z))


def metrics(block):
    order=block['order'];layers={}
    for layer in '24':
        positions=block['keys'][layer];dist=block['dist'][layer]
        assert len(positions)==16 and len(dist['feedback'])==16
        reference=[x for a in dist['feedback'] for x in a]
        assert len(reference)==96 and all(math.isfinite(x) and x>=0 for x in reference)
        m={'feedback':median(reference)}
        for name,step in [('A',8),('B',2)]:
            pairs=[(j,j+step) for j in range(16) if not j&step]
            written=[];slices=[[],[],[]]
            for (x,y),row in zip(pairs,dist[name],strict=True):
                assert row[:2]==[x,y] and len(row)==6
                assert all(math.isfinite(w) and w>=0 for w in row[2:]);written.extend(row[2:])
                for i in range(3):
                    a,b=positions[x][i],positions[y][i]
                    assert len(a)==len(b)==64
                    value=math.sqrt(sum((v-w)**2 for v,w in zip(a,b)))
                    assert math.isfinite(value);slices[i].append(value)
            leak=max([0.]+[v for idx,a in enumerate(slices) if name not in order[:idx+1] for v in a]);assert leak<=.0001
            m[name]=dict(positions=[median(x) for x in slices],prefix=leak,written=median(written))
        layers[layer]=m
    return layers


def track(root,stem,cue,order):
    key=f'{stem}-c{cue}';base=read(OLD/key/'trace.json.gz');block=read(root/f'{key}-{order}/order.json.gz')
    assert (block['key'],block['shared'],block['order'])==(key,base['shared'],order)
    old={(tuple(x['question']),x['receipt']):x for group in base['batches'] for x in group['rows']}
    results={};first=queries=0;errors=[];stable={}
    for row in block['rows']:
        s=tuple(row['support']);y=row['receipt'];ref=old[s,y]
        assert row['initial']==ref['initial']!=row['updated']
        assert s[-1]==cue and row['input']==[dict(zip('ABC',s))[k] for k in order]
        first+=best(row['first'])!=best(ref['prediction'])
        if order=='ABC':
            assert row['updated']==ref['updated'];errors.append(difference(row['first'],ref['prediction']))
        for j,raw in enumerate(row['queries']):
            form='ABC' if j<2 else order
            q=tuple(raw[form.index(k)] for k in 'ABC');assert q[-1]==cue
            assert sorted(abs(x-z) for x,z in zip(q,s))==[0,0,2]
            ix=ref['queries'].index(list(q));assert ix in (1,2)
            matched=j>=2;entry=(s[:2],q[:2],y,matched);assert entry not in results
            pre=row['pre'][j];post=row['post'][j];results[entry]=[best(pre),best(post)]
            assert stable.setdefault((q,matched),best(pre))==best(pre)
            if not matched:
                errors.append(difference(pre,ref['frozen'][ix]));queries+=best(pre)!=best(row['pre'][j+2])
                if order=='ABC':errors.append(difference(post,ref['after'][ix]))
            elif order=='ABC':errors.extend([difference(pre,row['pre'][j-2]),difference(post,row['post'][j-2])])
    assert len(results)==256 and len(block['gaps'])==len(block['errors'])==8
    assert max(errors)==max(block['errors'])<=1e-4 and max(block['gaps'])<=1e-4
    return results,dict(firstChanged=first,queryChanged=queries,layers=metrics(block),error=max(errors),keyGap=max(block['gaps']))


def pairs(tables,cue,seen):
    rows=[]
    for x in range(16,20):
        for z in range(24,28):
            q=(x,z,cue);s=[(x,z^2),(x^2,z)]
            if cue==35:s.reverse()
            for y in range(4):
                line=dict(query=list(q),receipt=y,held=q not in seen,supports=[[*v,cue] for v in s])
                for matched in (True,False):
                    suffix='Matched' if matched else 'Canonical'
                    entries=[(v,q[:2],y,matched) for v in s]
                    line[suffix.lower()]=[tables[cue][k][1] for k in entries]
                    line['off'+suffix]=[tables[cue][k][0] for k in entries]
                    line['wrong'+suffix]=[tables[69-cue][k][1] for k in entries]
                rows.append(line)
    return rows


def counts(rows):
    out={}
    for k in ('canonical','matched','offMatched','offCanonical','wrongMatched','wrongCanonical'):
        a=b=j=d=0
        for v in rows:
            u,w=v[k];y=v['receipt'];a+=u==y;b+=w==y;j+=u==y!=w;d+=u!=w
        out[k]=dict(related=a,repeat=b,joint=j,different=d,selectivity=a-b)
    return out


def verify(root,score):
    for seed in (282000,283000):
        for m in ('full','exclude'):
            stem=f'{seed}-{m}';seen=set();obs={34:{},35:{}}
            for step in (24,48,72,96):
                for r in read(OLD/f'{stem}-s{step}/train.json')['records']:
                    for s,q,y,z in r['rows'][:2]:seen.add(tuple(q))
            assert len(seen)==8
            for order in sorted(ORDERS):
                tables={}
                for c in (34,35):tables[c],obs[c][order]=track(root,stem,c,order)
                for c in (34,35):
                    meta=obs[c][order];rows=pairs(tables,c,seen);assert sum(x['held'] for x in rows)==48
                    meta.update(cases=rows,held=counts([x for x in rows if x['held']]),trained=counts([x for x in rows if not x['held']]))
            for c,orders in obs.items():
                for order,r in orders.items():
                    yes=True
                    for mode in ('canonical','matched'):
                        b=r['held'][mode];hits=b['joint'];ref=orders['ABC']['held'][mode]['joint']
                        yes &= hits>=24 and hits-ref>=5 and hits-r['held']['off'+mode.title()]['joint']>=5 and b['related']-b['repeat']>=15
                    r['passes']=yes
                criteria={}
                for layer in '24':
                    for attr in 'AB':
                        values={}
                        for last in 'ABC':
                            u,v=[r['layers'][layer][attr] for key,r in orders.items() if key[-1]==last]
                            values[last]=dict(key=(u['positions'][-1]+v['positions'][-1])/2,written=(u['written']+v['written'])/2)
                        for k,cutoff in [('key',.01),('written',.001)]:
                            baseline=values['C'][k];target=values[attr][k]
                            values[k+'Pass']=target>=max(2*baseline,baseline+cutoff)
                        criteria[layer+attr]=values
                equal(dict(orders=orders,criteria=criteria),score[f'{stem}-c{c}'])
    assert len(score)==8


def audit(root):
    for name,digest in read(STORE/'sources.json').items():
        path=HERE.parents[1]/name
        if not path.is_file() and name.startswith('core/'):path=HERE.parents[1]/'github_core'/name
        data=path.read_bytes()
        if path.suffix!='.gz':data=data.replace(b'\r\n',b'\n')
        assert sha256(data).hexdigest()==digest,name
    for name,digest in read(STORE/'records.json').items():
        assert sha256((root/name/'order.json.gz').read_bytes()).hexdigest()==digest,name
    score=read(STORE/'score.json');verify(root,score)
    for k,v in score.items():print(k,'stronger key & write',sum(x['keyPass'] and x['writtenPass'] for x in v['criteria'].values()),'orders passed',sum(x['passes'] for x in v['orders'].values()))
    print('Checked all 48 records, 3072 teaching events and both read orders.')


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('root',nargs='?',type=Path,default=STORE)
    audit(cli.parse_args().root)
