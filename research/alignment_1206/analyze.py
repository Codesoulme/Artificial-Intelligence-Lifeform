"""Paired geometry, receipt margins, decisions and old-task damage from saved scores."""
import argparse,gzip,json,math
from itertools import product
from pathlib import Path
from statistics import median

HERE=Path(__file__).resolve().parent
STORE=HERE/'results'
OLD=HERE.parent/'exclusion_1203/results'
ARMS=('native','tied','shuffle')
STEMS=tuple(f'{s}-{m}' for s,m in product((282000,283000),('full','exclude')))
LAYERS=('2','4')


def read(p):
    x=p.read_bytes()
    return json.loads(gzip.decompress(x) if p.suffix=='.gz' else x)


def top(x):
    assert len(x)==4 and all(map(math.isfinite,x))
    return x.index(max(x))


def margin(z,y):return z[y]-max(z[:y]+z[y+1:])


def cosine(a,b):
    assert len(a)==len(b)==64
    return math.fsum(u*v for u,v in zip(a,b))/(math.hypot(*a)*math.hypot(*b))


def coords(j,c):return [16+j//4,24+j%4,c]


def training(stem):
    seen=set()
    for step in (24,48,72,96):
        records=read(OLD/f'{stem}-s{step}/train.json')['records'];assert len(records)==24
        for r in records:
            a,b,_=r['rows'];assert a[1]==b[1];seen.add(tuple(a[1]))
    assert len(seen)==8
    return seen


def old_scores(rows):
    n=lost=fixed=before=after=0
    for r in rows:
        for i in range(16):
            a=top(r['before'][3+i])==i%4;b=top(r['after'][3+i])==i%4
            before+=a;after+=b;lost+=a and not b;fixed+=b and not a;n+=1
    assert n==1024 and after-before==fixed-lost
    return dict(n=n,before=before,after=after,lost=lost,fixed=fixed)


def pair(rows,opposite,j,c,y,seen):
    query=coords(j,c);indices=[(j^2,2),(j^8,1)]
    if c==35:indices.reverse()
    pre=[];pred=[];wrong=[];increments=[];angles={k:{'pre':[],'post':[]} for k in LAYERS}
    for source,ix in indices:
        row=rows[4*source+y];other=opposite[4*source+y]
        assert row['queries'][ix]==query and row['receipt']==other['receipt']==y
        assert row['question']==coords(source,c) and other['queries'][ix]==coords(j,69-c)
        u=row['before'][ix];v=row['after'][ix];pre.append(top(u));pred.append(top(v));wrong.append(top(other['after'][ix]))
        increments.append(margin(v,y)-margin(u,y))
        for layer in LAYERS:
            a=row['vectors'][layer]
            for phase in ('pre','post'):angles[layer][phase].append(cosine(a['key'],a[phase][ix-1]))
    assert pre[0]==pre[1]
    return dict(query=query,receipt=y,held=tuple(query) not in seen,supports=[coords(i,c) for i,_ in indices],
                frozen=pre[0],answers=pred,wrong=wrong,changes=increments,delta=increments[0]-increments[1],angles=angles)


def metrics(cases):
    def yes(r,key):return r[key][0]==r['receipt']!=r[key][1]
    count=lambda f:sum(f(r) for r in cases)
    a=count(lambda r:r['answers'][0]==r['receipt']);b=count(lambda r:r['answers'][1]==r['receipt'])
    stats=dict(n=len(cases),joint=count(lambda r:yes(r,'answers')),wrong=count(lambda r:yes(r,'wrong')),
               related=a,repeat=b,contrast=a-b,distinct=count(lambda r:r['answers'][0]!=r['answers'][1]),
               favorable=count(lambda r:r['delta']>.0001),delta=median(r['delta'] for r in cases),
               gainR=median(r['changes'][0] for r in cases),gainU=median(r['changes'][1] for r in cases))
    for layer in LAYERS:
        def diffs(stage):return [a-b for a,b in (r['angles'][layer][stage] for r in cases)]
        pre=diffs('pre');post=diffs('post')
        for i in range(0,len(pre),4):
            assert [v['receipt'] for v in cases[i:i+4]]==[0,1,2,3] and max(pre[i:i+4])-min(pre[i:i+4])<1e-5
        d=pre[::4]
        stats[layer]=dict(n=len(d),positive=sum(x>.0001 for x in d),gap=median(d),postGap=median(post),
                          r=median(x['angles'][layer]['pre'][0] for x in cases[::4]),
                          u=median(x['angles'][layer]['pre'][1] for x in cases[::4]))
    return stats


def gates(group):
    focus=group['tied']['held'];controls=[group[m]['held'] for m in ('native','shuffle')]
    conditions={k:focus[k]['positive']>=9 and focus[k]['gap']>=.001 and
                all(focus[k]['gap']-v[k]['gap']>=.0005 for v in controls) for k in LAYERS}
    conditions['margin']=focus['favorable']>=32 and focus['delta']>=.01 and all(focus['delta']-v['delta']>=.005 for v in controls)
    conditions['answers']=focus['joint']>=24 and all(focus['joint']-v['joint']>=5 for v in controls) and focus['contrast']>=15
    conditions['retain']=group['tied']['old']['lost']<=group['native']['old']['lost']+10
    return conditions


def decisions(data):
    out={}
    for m in ('full','exclude'):
        tests=[v['gates'] for k,v in data.items() if '-'+m+'-' in k];assert len(tests)==4
        stable=[k for k in LAYERS if all(t[k] for t in tests)]
        out[m]=dict(stable=stable,passed=bool(stable) and all(t[k] for t in tests for k in ('margin','answers','retain')))
    return out


def analyze(root):
    data={}
    for stem in STEMS:
        seen=training(stem)
        traces={(c,a):read(root/f'{stem}-c{c}-{a}/trace.json.gz') for c,a in product((34,35),ARMS)}
        for c in (34,35):
            key=f'{stem}-c{c}';group={}
            for a in ARMS:
                obj=traces[c,a];rows=obj['rows'];assert len(rows)==64 and (obj['key'],obj['arm'])==(key,a)
                cases=[pair(rows,traces[69-c,a]['rows'],j,c,y,seen) for j,y in product(range(16),range(4))]
                held=metrics([r for r in cases if r['held']]);trained=metrics([r for r in cases if not r['held']]);assert (held['n'],trained['n'])==(48,16)
                group[a]=dict(held=held,trained=trained,cases=cases,old=old_scores(rows),relative=obj['relative'],
                              original=obj['shared'],writer=obj['writer'],maxError=max(obj['errors']),maxGap=max(obj['gaps']))
            data[key]=dict(arms=group,gates=gates(group))
    return dict(conditions=data,decision=decisions(data))


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('root',nargs='?',type=Path,default=STORE)
    print(json.dumps(analyze(cli.parse_args().root),allow_nan=False,indent=2,sort_keys=True))
