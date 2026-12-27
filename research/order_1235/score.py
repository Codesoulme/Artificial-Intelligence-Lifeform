"""Paired replay of locked T1231 measurements, without reloading weights."""
from pathlib import Path
import sys,gzip,json,hashlib,time
from collections import defaultdict

HERE=Path(__file__).resolve().parent
SRC=HERE.parent/'mixed_1234'/'results'


def check():
    if any((p/'STOP').exists() for p in (HERE,HERE/'results',SRC,SRC.parent)):
        raise SystemExit('STOP')


def read(p):
    data=p.read_bytes()
    return json.loads(gzip.decompress(data) if p.suffix=='.gz' else data)


def digest(p):
    data=p.read_bytes()
    return hashlib.sha256(data if p.suffix=='.gz' else data.replace(b'\r\n',b'\n')).hexdigest()


def decide(z,energy):
    a,b,*_=sorted(energy)
    gap=(b-a)/sum(energy) if sum(energy) else 0.
    return dict(raw=z.index(max(z)),gap=gap,issued=gap>=.125)


def replay():
    check();records=read(SRC/'records.json');episodes={};elapsed=0
    assert digest(SRC/'score.json')==records['score.json']
    prev=read(SRC/'score.json');inputs={'score.json':records['score.json']}
    for key in sorted(records):
        if not key.endswith('.gz') or '-p0/' in key:continue
        check();path=SRC/key;inputs[key]=digest(path);assert inputs[key]==records[key]
        d=read(path);s=str(d['seed']);c=d['cue']
        for batch in d['batches']:
            for i,row in enumerate(batch['rows']):
                r=row['steps'][-1];a=[]
                for j in range(2):
                    assert r['scope'][j]==1 and sum(r['energy'][j])==0
                    start=time.perf_counter_ns();a.append(decide(r['rank'][j],r['value'][j]));elapsed+=time.perf_counter_ns()-start
                n=d['part']+i;m=batch['mode']
                v,=[x for x in prev['seeds'][s]['rows'] if (x['first'],x['number'],x['mode'])==(c,n,m)]
                for z,y in zip(a,v['targets'],strict=True):
                    assert z['raw']==y['raw'] and z['gap']==y['gap'] and z['issued']==(y['answer'] is not None)
                assert v['state']==r['updated']
                episodes[s,c,n,m]=(row,a)
    assert len(episodes)==288
    rows=[]
    def pair(s,n,j,kind,group,c1,m1,c2,m2):
        x,u=episodes[s,c1,n,m1];y,v=episodes[s,c2,n,m2]
        assert x['initial']==y['initial']
        left,right=[[(a['item'],a['receipt']) for a in z['steps']] for z in (x,y)]
        if c1!=c2:
            assert m1==m2 and c1==34+j and right==[left[i^1] for i in range(6)]
        else:
            diff,=[k for k in range(6) if left[k]!=right[k]]
            side=j if kind=='self' else 1-j
            assert left[diff][0]==right[diff][0]==3*side+2 and diff in (4,5)
            assert x['steps'][:diff]==y['steps'][:diff]
            assert x['steps'][diff]['pre']==y['steps'][diff]['pre']
            assert (diff==4)==(c1==side+34)
        rows.append(dict(seed=s,number=n,side=j,kind=kind,group=group,left=[c1,m1],right=[c2,m2],
                         x=u[j],y=v[j],states=[z['steps'][-1]['updated'] for z in (x,y)]))
    for s in ('282000','283000'):
        for n in range(24):
            for j in (0,1):
                a,b=34+j,35-j;other=('UD','DU')[j];own=other[::-1]
                for c,g in ((a,'after'),(b,'before')):
                    pair(s,n,j,'other',g,c,'UU',c,other)
                    pair(s,n,j,'self',g,c,'UU',c,own)
                for m,g in [('UU','both'),(other,'mixed'),(own,'repeat')]:
                    pair(s,n,j,'orderD' if m==own else 'orderU',g,a,m,b,m)
    return dict(rows=rows,inputs=inputs),elapsed


def tally(rows):
    diff=[abs(r['x']['gap']-r['y']['gap']) for r in rows]
    return dict(n=len(rows),raw=sum(r['x']['raw']!=r['y']['raw'] for r in rows),
                drop=sum(r['x']['issued'] and not r['y']['issued'] for r in rows),
                rise=sum(r['y']['issued'] and not r['x']['issued'] for r in rows),
                flip=sum(r['x']['issued']!=r['y']['issued'] for r in rows),
                mean=sum(diff)/len(diff),maximum=max(diff),
                left=sum(r['x']['issued'] for r in rows),right=sum(r['y']['issued'] for r in rows))


def score(doc):
    cells=defaultdict(list)
    for r in doc['rows']:
        for s in ('all',r['seed']):
            for g in ('all',r['group']):cells['-'.join([r['kind'],s,g])].append(r)
    a={k:tally(v) for k,v in cells.items()};checks={}
    for kind in ('other','orderU','orderD','self'):
        v=a[kind+'-all-all'];assert v['n']==(96 if kind=='orderD' else 192)
        checks[kind]=v['flip']*20>=v['n'] and all(a[kind+'-'+s+'-all']['flip']>0 for s in ('282000','283000'))
    return dict(cells=a,checks=checks)


def run(dest):
    doc,elapsed=replay();report=score(doc);check()
    if dest:
        dest.mkdir();raw=json.dumps(doc,sort_keys=True,separators=(',',':')).encode()
        (dest/'decisions.json.gz').write_bytes(gzip.compress(raw,mtime=0))
        for key,v in [('score',report),('timing',dict(ns=elapsed,count=576))]:
            (dest/(key+'.json')).write_bytes((json.dumps(v,indent=2,sort_keys=True)+'\n').encode())
    else:
        assert doc==read(HERE/'results/decisions.json.gz') and report==read(HERE/'results/score.json')
    print('T1235 verified',len(doc['rows']),'paired decisions')


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    run(Path(sys.argv[1]) if len(sys.argv)>1 else None)
