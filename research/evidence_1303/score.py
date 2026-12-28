"""Distinguish disagreement, no evidence, uncertain decisions and known answers."""
from pathlib import Path
import sys
import time
from train import read,save,ROOT,MAIN,MODELS,digest,SEEDS


def classify(p):
    return [int(z>=.9) if z>=.9 or z<=.1 else None for z in p]


def answer(pair):
    return 0 if pair==[1,0] else 1 if pair==[0,1] else None


def consistent(values):
    return values[0] if len(set(values))==1 else None


def reference(seed):
    p=ROOT.parent/'pooling_1301/results'
    k=seed+'.json.gz'
    assert digest(p/k)==read(p/'records.json')[k]
    return read(p/k)['rows']


def evaluate(fit,root=ROOT/'results'):
    out={}
    for seed in map(str,SEEDS):
        r=read(root/(seed+'.json.gz'))
        base=reference(seed)
        for key,items in r['snap'].items():
            n,k,q=map(int,key.split('/'))
            case=fit['snap'][n]['kinds'][k-1]
            y=case['mem'][case['codes'].index(case['query'][q])]
            tests=[]
            for m,item in enumerate(items):
                want=[0,0] if m in (2,3) else [1,1] if m>=6 else [1-y,y]
                preds={name:classify(item[name]) for name in MODELS}
                tests.append(dict(want=want,pred=preds,same={z:item[z]==items[0][z] for z in MODELS}))
            out[seed+'/s/'+key]=tests
        for key,items in r['noise'].items():
            w,f,j=key.split('/')
            t=fit['noise'][w][int(j)]
            tests=[]
            for i,item in enumerate(items):
                x=t['order'][0][i]
                origin=sum(1<<z for u,z in enumerate(t['p']) if x>>u&1)
                codes=[(1<<a)+(1<<b) for a in range(int(w)) for b in range(a+1,int(w))]
                y=t['mem'][codes.index(origin)] if origin in codes else None
                choices={'enum':base[key][i]['actions']['enum']}
                for name in MODELS:
                    choices[name]=answer(classify(item['direct'][name]))
                    choices[name+'R']=consistent([answer(classify(a[name])) for a in item['repaired']])
                tests.append(dict(want=y,actions=choices))
            out[seed+'/n/'+key]=tests
    return out


def score(rows,fit):
    groups={}
    checks={}
    for seed in map(str,SEEDS):
        for k in range(1,5):
            for mode in range(8):
                key=f'{seed}/s/{k}/{mode}'
                tests=[rows[f'{seed}/s/{n}/{k}/{q}'][mode] for n in range(32) for q in range(8)]
                groups[key]={}
                for m in MODELS:
                    groups[key][m]=dict(states=sum(t['pred'][m]==t['want'] for t in tests),
                        actions=sum(answer(t['pred'][m])==answer(t['want']) for t in tests),
                        unsafe=sum(answer(t['pred'][m]) is not None and answer(t['want']) is None for t in tests),
                        repeat=sum(t['same'][m] for t in tests))
                a=groups[key][MAIN]
                checks[key]=a['states']>=244 and a['actions']==256 and (mode!=5 or a['repeat']==256)
        for w in (4,6,8):
            for f in range(3):
                key=f'{seed}/n/{w}/{f}'
                tests=[x for j in range(48) for x in rows[f'{key}/{j}']]
                groups[key]={}
                for m in tests[0]['actions']:
                    z=dict(correct=0,wrong=0,skip=0,unsafe=0,covered=0)
                    for r in tests:
                        p=r['actions'][m]
                        valid=r['actions']['enum'] is not None
                        z['skip' if p is None else 'correct' if p==r['want'] else 'wrong']+=1
                        z['unsafe']+=int(not valid and p is not None)
                        z['covered']+=int(valid and p==r['want'])
                    groups[key][m]=z
                if f<2:
                    a=groups[key][MAIN]
                    checks[key]=not(a['wrong'] or a['unsafe']) and a['covered']>=.95*groups[key]['enum']['correct']
    return dict(groups=groups,checks=checks,keep=all(checks.values()))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    start=time.perf_counter_ns()
    model=read((Path(sys.argv[2]) if len(sys.argv)>1 else ROOT/'results')/'fit.json')
    rows=evaluate(model,Path(sys.argv[2]) if len(sys.argv)>1 else ROOT/'results')
    doc=score(rows,model)
    duration=time.perf_counter_ns()-start
    if len(sys.argv)==1:
        root=ROOT/'results'
        assert rows==read(root/'decisions.json.gz') and doc==read(root/'score.json')
        assert all(digest(root/k)==v for k,v in read(root/'records.json').items())
    else:
        root=Path(sys.argv[1])
        save(root,'decisions.json.gz',rows)
        save(root,'score.json',doc)
        save(root,'score-time.json',dict(ns=duration))
    print('Checked response transfer',doc['keep'])
