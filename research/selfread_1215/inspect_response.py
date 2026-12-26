"""Only read paired traces. Do not alter the model or generate answers."""
from pathlib import Path
import sys,json,hashlib,gzip,math
HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'center_1214/results'


def stop():
    if any((p/'STOP').exists() for p in (HERE,HERE/'results',HERE/'evidence',HERE.parent,HERE.parents[1],BASE,BASE.parent)):
        raise SystemExit('STOP')


def trace(name):
    stop();key=f'{name}/trace.json.gz';raw=(BASE/key).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==json.loads((BASE/'records.json').read_bytes())[key]
    return json.loads(gzip.decompress(raw))


def save(dest,rows,summary):
    stop()
    if dest:dest.mkdir(parents=True,exist_ok=False)
    for k,v in [('rows',rows),('summary',summary)]:
        raw=(json.dumps(v,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode()
        if dest:(dest/(k+'.json')).write_bytes(raw)
        else:assert raw==(HERE/'results'/(k+'.json')).read_bytes().replace(b'\r\n',b'\n')
    print('paired diagnostics',len(rows),summary['passed'])


def centered(a,b):
    d=[x-y for x,y in zip(a,b,strict=True)];assert len(d)==4 and all(map(math.isfinite,d))
    return [x-sum(d)/4 for x in d]


def indicator(s,q):
    norm=sum(x*x for x in s)
    if norm<=1e-10:return None
    return sum(x*y for x,y in zip(s,q,strict=True))/norm


def unique(v):
    return v.index(max(v)) if v.count(max(v))==1 else None


def analyze(doc,c,seed,field):
    pairs={};same=old=invalid=0
    for b in doc['batches']:
        for r in b['rows']:
            x=r['question'];y=r['receipt'];a=r[field];z=r['frozen']
            change=[centered(v,w) for v,w in zip(a,z,strict=True)]
            assert len(change)==19 and x==r['queries'][0] and x[2]==c
            s=change[0];values=[indicator(s,q) for q in change]
            valid=values[0] is not None
            same+=valid and unique(s)==y;invalid+=not valid
            old+=sum(u is None or u>.5 for u in values[3:])
            for i in (1,2):
                q=r['queries'][i]
                if (q[1]-q[0])%4==(0 if seed==282000 else 2):continue
                tag='R' if q[c-34]==x[c-34] else 'U'
                case=pairs.setdefault((*q,y),{});assert tag not in case
                case[tag]=dict(source=x,value=values[i],selfTop=unique(s),top=unique(change[i]),
                               prior=z[i].index(max(z[i])),winner=a[i].index(max(a[i])))
    rows=[]
    for key,d in sorted(pairs.items()):
        u,v=d['R'],d['U'];y=key[-1];p,q=u['value'],v['value']
        valid=p is not None and q is not None
        joint=valid and p>.5>=q;match=u['selfTop']==v['selfTop']==u['top']==y
        native=u['winner']==y!=v['winner']
        rows.append(dict(key=key,**d,ordered=valid and p>q,split=joint,hit=joint and match,actual=native,
                         bothHigh=valid and min(p,q)>.5,bothLow=valid and max(p,q)<=.5,
                         reversed=valid and p<=.5<q,blocked=joint and match and not native,
                         held=v['prior']==y==v['winner'],upOther=q is not None and q>0))
    assert len(rows)==48 and len(doc['batches'])==8
    stats={k:sum(r[k] for r in rows) for k in ('ordered','split','hit','actual','bothHigh','bothLow','reversed','blocked','held','upOther')}
    return rows,dict(**stats,same=same,old=old,invalid=invalid)


def run():
    assert indicator([0]*4,[1]*4) is None
    s=centered([2,0,0,0],[0]*4)
    assert indicator(s,[v/2 for v in s])==.5 and unique([1,1,0,0]) is None
    rows={};stats={};gates={}
    for seed in (282000,283000):
        for c in (34,35):
            def key(m):return f'{seed}-{m}-c{c}'
            for m in ('constant','cue'):
                d=trace(key(m));assert (d['seed'],d['method'],d['cue'])==(seed,m,c)
                for label,f in ((m,'after'),(m+'Off','disabled')):
                    rows[key(label)],stats[key(label)]=analyze(d,c,seed,f)
            v=stats[key('cue')]
            gates[key('cue')]=dict(count=v['hit']>=36,lead=v['hit']>=5+max(stats[key(a)]['hit'] for a in ('constant','cueOff')),
                                    same=v['same']>=39,old=v['old']<=51)
    return rows,dict(stats=stats,gates=gates,passed=all(all(g.values()) for g in gates.values()))


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    save(Path(sys.argv[1]) if len(sys.argv)>1 else None,*run())
