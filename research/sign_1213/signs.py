"""Paired sign diagnostic. Only archived scores, never passed back to the model."""
from pathlib import Path
import argparse,gzip,json,hashlib,math,statistics
ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'projection_1212/results'
EPS=1e-5
METHODS=('cue','cueOff','constant','constantOff')


def stop():
    if any((p/'STOP').exists() for p in (ROOT,ROOT/'results',ROOT/'evidence',SOURCE,SOURCE.parent,ROOT.parent,ROOT.parents[1])):
        raise SystemExit('STOP')


def trace(key):
    f=key+'/trace.json.gz';raw=(SOURCE/f).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==json.loads((SOURCE/'records.json').read_bytes())[f]
    return json.loads(gzip.decompress(raw))


def margin(v,y):return v[y]-max(v[:y]+v[y+1:])


def pair(a,b):
    return dict(up=a>EPS,down=b< -EPS,both=a>EPS and b< -EPS,rise=a>EPS and b>EPS,
                otherUp=b>EPS,otherFlat=abs(b)<=EPS,relatedDown=a< -EPS,relatedFlat=abs(a)<=EPS)


def one(before,after,y):
    def change(i):return margin(after[i],y)-margin(before[i],y)
    effect=change(y);specific=effect-statistics.mean(change(i) for i in range(4) if i!=y)
    delta=[x-z for x,z in zip(after[y],before[y],strict=True)]
    best=lambda x:x.index(max(x))
    return dict(effect=effect,specific=specific,old=best(before[y]),winner=best(after[y]),delta=best(delta),
                deltaTied=delta.count(max(delta))>1,prior=margin(before[y],y),final=margin(after[y],y))


def cases(data,s,c,field,held):
    store={}
    for b in data['batches']:
        for r in b['rows']:
            a=r['receipt'];q=r['question']
            for i in (1,2):
                u=tuple(r['queries'][i])
                if u not in held:continue
                tag='R' if q[c-34]==u[c-34] else 'U'
                group=store.setdefault((u,tag),{});assert a not in group
                group[a]=(r['frozen'][i],r[field][i])
    assert len(store)==24
    rows=[]
    for q in sorted(held):
        for y in range(4):
            def side(tag):
                v=store[q,tag];assert len(v)==4
                return one(*zip(*(v[i] for i in range(4))),y)
            a,b=side('R'),side('U');assert a['old']==b['old']
            rows.append(dict(key=[*q,y],R=a,U=b))
    return rows


def summarize(rows):
    count=lambda test:sum(bool(test(v['R'],v['U'],v['key'][-1])) for v in rows)
    result=dict(n=len(rows),passed=count(lambda a,b,y:a['winner']==y!=b['winner']),
        related=count(lambda a,b,y:a['winner']==y),repeat=count(lambda a,b,y:b['winner']==y),
        raisedMiss=count(lambda a,b,y:a['effect']>EPS and a['winner']!=y),
        priorHeld=count(lambda a,b,y:b['old']==y==b['winner']),
        acquired=count(lambda a,b,y:b['old']!=y==b['winner']),
        deltaRelated=count(lambda a,b,y:a['delta']==y),deltaOther=count(lambda a,b,y:b['delta']==y),
        deltaJoint=count(lambda a,b,y:a['delta']==y!=b['delta']),deltaTies=count(lambda a,b,y:a['deltaTied'] or b['deltaTied']))
    for k in ('effect','specific'):
        z=[pair(v['R'][k],v['U'][k]) for v in rows]
        result[k]={f:sum(x[f] for x in z) for f in z[0]}
        for tag in ('R','U'):result[k][tag]=statistics.median(v[tag][k] for v in rows)
    return result


def run():
    assert pair(0,0)['otherFlat'] and not pair(EPS,-EPS)['both'] and pair(2,1)['rise'] and pair(1,-1)['both']
    zero=[[0.]*4 for _ in range(4)];up=[[float(i==j) for j in range(4)] for i in range(4)]
    down=[[-x for x in a] for a in up]
    for k in ('effect','specific'):
        f=lambda a:one(zero,a,1)[k]
        assert pair(f(up),f(down))['both'] and pair(f(up),f(up))['rise'] and not pair(f(zero),f(zero))['both']
    original=json.loads((SOURCE/'score.json').read_bytes())['results'];traces={};stats={};gates={}
    for s in (282000,283000):
        for c in (34,35):
            stop();ref=original[str(s)]['methods']
            for name in METHODS:
                arm=name.removesuffix('Off');key=f'{s}-{name}-c{c}';source=trace(f'{s}-{arm}-c{c}')
                assert (source['seed'],source['cue'],source['method'])==(s,c,arm)
                r=ref[name][str(c)];held={tuple(v['query']) for v in r['cases'] if v['held']};assert len(held)==12
                rows=cases(source,s,c,'disabled' if name!=arm else 'after',held);traces[key]=rows
                d=stats[key]=summarize(rows);assert d['n']==48
                assert [d[x] for x in ('passed','related','repeat')]==[r['held'][x] for x in ('joint','related','repeat')]
                assert d['repeat']==d['priorHeld']+d['acquired']
            for k in ('effect','specific'):
                def n(m):return stats[f'{s}-{m}-c{c}'][k]['both']
                gates[f'{s}-c{c}-{k}']=n('cue')>=max(36,n('cueOff')+5,n('constant')+5)
    return traces,dict(stats=stats,gates=gates,passed=all(gates.values()))


def write(dest,output):
    stop()
    if dest:dest.mkdir(parents=True,exist_ok=False)
    for k,x in zip(('rows','summary'),output,strict=True):
        raw=(json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode()
        if dest:(dest/(k+'.json')).write_bytes(raw)
        else:assert (ROOT/'results'/(k+'.json')).read_bytes().replace(b'\r\n',b'\n')==raw
    print('checked',len(output[0]),'conditions',output[1]['passed'])


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('dest',type=Path,nargs='?')
    write(cli.parse_args().dest,run())
