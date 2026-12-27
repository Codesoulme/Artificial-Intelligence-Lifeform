"""Fit finite selection tables using old question-answer demonstrations only."""
from pathlib import Path
import gzip
import hashlib
import json
import sys
import time

HOME=Path(__file__).resolve().parent
sys.path.insert(0,str(HOME.parent))
from ties_1260.readout import predict

CURVE=(0,1,2,4,8,16,24)
CUES=(34,35)


def read(p):
    data=p.read_bytes()
    return json.loads(gzip.decompress(data) if p.suffix=='.gz' else data)


def digest(p):
    data=p.read_bytes()
    return hashlib.sha256(data if p.suffix=='.gz' else data.replace(b'\r\n',b'\n')).hexdigest()


def archive(folder,name):
    root=HOME.parent/folder/'results'
    assert digest(root/name)==read(root/'records.json')[name]
    return read(root/name)


def save(root,name,data):
    root.mkdir(exist_ok=True)
    content=(json.dumps(data,sort_keys=True,indent=2)+'\n').encode()
    with (root/name).open('xb') as f:
        f.write(gzip.compress(content,mtime=0) if name.endswith('.gz') else content)


PARAMS=archive('ties_1260','weights.json')


def swap(q):
    x,y,c=q
    return y,x,c


def flip(pool):
    return [(swap(x),v) for x,v in pool]


def answers(query,pool,masks):
    buckets=[[] for _ in range(8)]
    for x,y in pool:
        assert tuple(x)!=tuple(query) and y in range(4)
        typ=sum(w for w,a,b in zip((4,2,1),query,x,strict=True) if a==b)
        buckets[typ].append(y)
    occupied=sum(1<<j for j,v in enumerate(buckets) if v)
    known={}
    for mask in masks:
        key=mask & occupied
        if key not in known:
            vals=[y for j,ys in enumerate(buckets) if key>>j&1 for y in ys]
            known[key]=None if len(vals)>3 else predict([vals.count(i) for i in range(4)],PARAMS)['answer']
        yield known[key]


def select(query,pool,masks):
    options=set(answers(query,pool,masks))
    assert options
    return options.pop() if len(options)==1 else None


def demonstrations():
    folder='trigger_1257'
    rows=archive(folder,'decisions.json.gz')
    layouts={s:archive(folder,'282000-c34-'+s+'-always.json.gz')['questions'][:8] for s in ('ab','ba')}
    for n in range(24):
        examples=[]
        for step in range(1,10):
            pools=[]
            targets=[]
            for tag,j in [('ab',n),('ba',(n+7)%24)]:
                row=rows[f'{tag}-282000-34-{j:02}-{step}']
                state=row['arms']['when']
                q=layouts[tag]
                pools.append([(tuple(x),state['protected'][k]) for k,x in enumerate(q[2:]) if state['active'][2+k]])
                targets.append([(tuple(x),r['gold']) for x,r in zip(q[:2],row['table'],strict=True)])
            full=sorted(pools[0]+pools[1])
            assert len(set(x for x,_ in full))==len(full)
            for own,task in zip(pools,targets,strict=True):
                for x,y in task:
                    examples.append((x,full,sorted(own),y))
        assert len(examples)==36
        yield examples


def best(loss):
    low=min(loss)
    winners=[m for m,v in enumerate(loss) if v==low]
    unknown=[j for j in range(8) if len({m>>j&1 for m in winners})>1]
    return dict(loss=loss,minimum=low,winners=winners,unknown=unknown)


def fit():
    losses={name:{str(c):[0]*256 for c in CUES} for name in ('mixed','single','swapped')}
    def report():
        return {c:best(row.copy()) for c,row in losses['mixed'].items()}
    curve={'0':report()}
    for n,examples in enumerate(demonstrations(),1):
        for q,full,one,gold in examples:
            cue=str(q[2])
            for name,x,p in [('mixed',q,full),('single',q,one),('swapped',swap(q),flip(full))]:
                loss=losses[name][cue]
                for k,v in enumerate(answers(x,p,range(256))):
                    loss[k]+=int(v!=gold)
        if n in CURVE:
            curve[str(n)]=report()
    both=[sum(v) for v in zip(*losses['mixed'].values(),strict=True)]
    return dict(curve=curve,shared=best(both),
                single={k:best(v) for k,v in losses['single'].items()},
                swapped={k:best(v) for k,v in losses['swapped'].items()})


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    start=time.perf_counter_ns()
    result=fit()
    duration=time.perf_counter_ns()-start
    if len(sys.argv)==1:
        assert result==read(HOME/'results/fit.json')
    else:
        save(Path(sys.argv[1]),'fit.json',result)
        save(Path(sys.argv[1]),'fit-time.json',dict(ns=duration))
    print('Fitted on 864 demonstrations',[(k,v['minimum'],v['winners']) for k,v in result['curve']['24'].items()])
