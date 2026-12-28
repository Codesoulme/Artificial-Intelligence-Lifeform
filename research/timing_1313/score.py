"""Evaluate temporal abstention, storage stability and matched-pair recovery."""
from pathlib import Path
import sys
import time
from train import read,save,digest,ROOT,SEEDS,STARTS,MAIN


def decide(p):
    return 1 if p>=.8 else 0 if p<=.2 else -1


def evaluate(fit,root=ROOT/'results'):
    rows={}
    for seed in map(str,SEEDS):
        d=read(root/(seed+'.json.gz'))
        for name,seq in d['records'].items():
            pred={k:list(map(decide,v)) for k,v in seq.items()}
            gaps=[abs(a-b) for key,ref in d['ref'].items() for a,b in zip(seq[key],ref)]
            mismatch=sum(decide(a)!=decide(b) for key,ref in d['ref'].items() for a,b in zip(seq[key],ref))
            cond={str(b):list(map(decide,d['conditional'][name+'/'+str(b)])) for b in (0,1)}
            rows[seed+'/'+name]=dict(pred=pred,gap=max(gaps),mismatch=mismatch,means=cond)
    return rows


def counts(cases):
    right=sum(x==y for x,y in cases)
    skip=sum(x<0 for x,y in cases)
    bad=len(cases)-skip-right
    return dict(correct=right,defer=skip,wrong=bad,cost=bad*4+skip)


def metric(row):
    p=row['pred']
    stable=[(p[str(y)][i],y) for y in (0,1) for i in range(36)]
    when=[i+1 for y in (0,1) for i,v in enumerate(p[str(y)][:9]) if v<0]
    theory=[i+1 for seq in row['means'].values() for i,v in enumerate(seq) if v<0]
    runs={}
    for start in STARTS:
        a=[]
        shift=[]
        pulse=[]
        for b in (0,1):
            for path in ('change','burst'):
                seq=p[f'{b}/{start}/{path}'][start-1:]
                y=1-b if path=='change' else b
                a.extend((x,y) for x in seq[:2])
                dest=shift if path=='change' else pulse
                dest.extend((x,y) for x in seq[2:])
        runs[str(start)]=dict(amb=counts(a),change=counts(shift),burst=counts(pulse),cost=counts(a+shift+pulse)['cost'])
    return dict(stable=counts(stable),outside=counts([(p[str(b)][i],b) for b in (0,1) for i in range(9,36)]),
                when=sorted(when),theory=sorted(theory),center=sum(when)/len(when) if when else None,runs=runs)


def score(rows,fit):
    g={k:metric(v) for k,v in rows.items()}
    checks={}
    for s in map(str,SEEDS):
        a,b=[g[f'{s}/{t}/next']['center'] for t in (0,2)]
        checks[s+'/reference']=rows[s+'/0/next']['mismatch']==0
        checks[s+'/delay']=a is not None and b is not None and b>=a+1
        for t in (0,2):
            key=f'{s}/{t}/{MAIN}'
            z=g[key]
            checks[key+'/stable']=z['stable']['wrong']==0 and 20*z['stable']['correct']>=19*72
            for start,r in z['runs'].items():
                checks[key+'/'+start]=r['amb']['defer']==8 and r['change']['correct']>=9 and r['burst']['correct']>=9 and r['cost']<=12
    return dict(groups=g,checks=checks,keep=all(checks.values()))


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
