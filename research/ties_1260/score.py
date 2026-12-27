"""Bound the exact frozen readout and replay the paired records."""
from pathlib import Path
import gzip
import hashlib
import json
import sys
import time
from readout import predict, convert
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from scale_1259.readout import decide

PREV=HERE.parent/'scale_1259/results'
MODES=('original','floatTie','exact','exactTie')


def read(p):
    raw=p.read_bytes()
    return json.loads(gzip.decompress(raw) if p.suffix=='.gz' else raw)


def digest(p):
    data=p.read_bytes()
    return hashlib.sha256(data if p.suffix=='.gz' else data.replace(b'\r\n',b'\n')).hexdigest()


def load(k):
    assert digest(PREV/k)==read(PREV/'records.json')[k]
    return read(PREV/k)


def certificate(params):
    a,b,c,d,e,f=params['numerators']
    u=d+e
    assert e<0 and u>0
    proof={}
    first=None
    for k in range(2,257):
        full=a+f*k+u*(k-1)
        gaps=[]
        caps=[]
        for n in range(1,k):
            gap=(d-b)*n+(e-c)*n*n
            # Other candidates contribute at most u per observation.
            cap=a+f*k+b*n+c*n*n+u*(k-1-n)
            if gap>0:
                gaps.append(gap)
            else:
                caps.append(cap)
                if gap<0 and cap>0 and first is None:
                    assert n>1
                    first=dict(k=k,n=n,score=cap,lead=-gap,zeroScore=cap+gap)
        proof[str(k)]=dict(full=full,minGap=min(gaps),maxCap=max(caps,default=None),
                           byGap=len(gaps),byCap=len(caps),
                           valid=(full>0 and (d-b)+(e-c)>0 and all(z<=0 for z in caps)))
    return dict(byK=proof,first=first)


def replay(params):
    weights=load('weights.json')['size']
    assert convert(weights)==params
    previous=load('decisions.json.gz')
    tests={}
    def evaluate(label,h,group):
        ref,tie=decide(h,weights)
        now=predict(h,params)
        gold=h.index(0) if h.count(0)==1 else None
        answers=dict(original=ref,floatTie=None if tie else ref,exact=now['first'],exactTie=now['answer'])
        tests[label]=dict(group=group,gold=gold,answers=answers)
    for key,r in previous['tests'].items():
        values=list(map(int,key))
        evaluate(key,values,'prior' if len(values)<=8 else 'stress')
        assert tests[key]['gold']==r['gold'] and tests[key]['answers']['original']==r['answers']['size']
    for k in range(2,65):
        for n in range(1,k):
            h=[n]+[1]*(k-1-n)+[0]*n
            evaluate(f'{k}-{n}-first',h,'first')
            evaluate(f'{k}-{n}-last',h[1:]+h[:1],'last')
    return dict(tests=tests,observed=previous['observed'])


def score(params,rows):
    report=certificate(params)
    groups={}
    for name in ('prior','stress','first','last','observed'):
        counts=dict(n=0,required=0,changed=0,changedTie=0)
        for m in MODES:
            counts[m]=dict(miss=0,wrong=0,falseAnswer=0,fixed=0,lost=0)
        source=rows['observed'] if name=='observed' else rows['tests']
        for key,r in source.items():
            if name!='observed' and r['group']!=name:
                continue
            gold=r['gold']
            choices=rows['tests'][r.get('ref',key)]['answers']
            counts['n']+=1
            counts['required']+=int(gold is not None)
            counts['changed']+=int(choices['original']!=choices['exact'])
            counts['changedTie']+=int(choices['floatTie']!=choices['exactTie'])
            for m,ans in choices.items():
                if ans!=gold:
                    counts[m]['falseAnswer' if gold is None else 'miss' if ans is None else 'wrong']+=1
                counts[m]['fixed']+=int(ans==gold!=choices['original'])
                counts[m]['lost']+=int(ans!=gold==choices['original'])
        groups[name]=counts
    assert [v['n'] for v in groups.values()]==[8787,399,2016,2016,6912]
    valid=all(report['byK'][str(k)]['valid'] for k in range(2,65))
    passes=(valid and all(not r['changed'] and not r['changedTie'] and not r['exactTie']['lost']
             and (name=='observed' or all(r['exactTie'][k]==0 for k in ('miss','wrong','falseAnswer')))
             for name,r in groups.items()))
    return dict(groups=groups,certificate=report,passes=passes)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    start=time.perf_counter_ns()
    params=convert(load('weights.json')['size'])
    rows=replay(params)
    doc=score(params,rows)
    timing=dict(ns=time.perf_counter_ns()-start)
    if len(sys.argv)==1:
        root=HERE/'results'
        assert rows==read(root/'decisions.json.gz') and params==read(root/'weights.json')
        assert doc==read(root/'score.json')
        assert all(digest(root/k)==v for k,v in read(root/'records.json').items())
    else:
        root=Path(sys.argv[1])
        root.mkdir(exist_ok=True)
        for k,v in [('score.json',doc),('decisions.json.gz',rows),('timing.json',timing),('weights.json',params)]:
            data=(json.dumps(v,sort_keys=True,indent=2)+'\n').encode()
            with (root/k).open('xb') as fp:
                fp.write(gzip.compress(data,mtime=0) if k.endswith('.gz') else data)
    print('Verified 63 sizes, replay and analytical extension',doc['passes'])
