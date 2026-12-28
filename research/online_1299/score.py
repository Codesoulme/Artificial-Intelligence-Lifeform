"""Count safe transfer, errors before feedback and retention after feedback."""
from pathlib import Path
import sys
import time
from train import ROOT,SEEDS,MAIN,METHODS,read,save,digest


def evaluate(fit,root=ROOT/'results'):
    rows={}
    for seed in map(str,SEEDS):
        doc=read(root/(seed+'.json.gz'))
        for key,events in doc['rows'].items():
            n,j,f,d=map(int,key.split('/'))
            mem=doc['memories'][j]
            count=0
            tests=[]
            for i,r in enumerate(events):
                s=fit['streams'][n]['source'][i]
                count+=int(r['pair'] is not None)
                want=(n+j)%2 if not s else mem[s]^int(i>=10 and s==3 and d)
                tests.append(dict(s=s,want=want,asked=count,**r))
            rows[seed+'/'+key]=tests
    return rows


def score(rows,fit):
    groups={}
    checks={}
    for seed in map(str,SEEDS):
        for f in range(5):
            for d in range(2):
                name=f'{seed}/{f}/{d}'
                seq=[rows[f'{seed}/{n}/{j}/{f}/{d}'] for n in range(24) for j in range(8)]
                methods={}
                for m in METHODS:
                    z=dict(correct=0,wrong=0,skip=0,late=0,old=0)
                    for events in seq:
                        for i,r in enumerate(events):
                            p=r['actions'][m]
                            ok=p==r['want']
                            z['correct' if ok else 'skip' if p is None else 'wrong']+=1
                            z['late']+=int(i>=15 and not ok)
                            z['old']+=int(i>=15 and r['s'] not in (0,3) and not ok)
                    methods[m]=z
                flags={k:sum(r[k] for events in seq for r in events) for k in ('novel','conflict','split','empty')}
                groups[name]=dict(methods=methods,flags=flags)
                if f<4:
                    checks[name+'/known']=all(r['actions'][MAIN] is not None for e in seq for r in e
                                                if r['asked']==3 and r['s']!=0)
                    checks[name+'/unseen']=all(r['actions'][MAIN] is None for e in seq for r in e[:15] if not r['s'])
                    checks[name+'/late']=methods[MAIN]['late']==0
                    checks[name+'/errors']=all(sum(r['actions'][MAIN] not in (None,r['want']) for r in e)<=d
                        and all(r['actions'][MAIN] in (None,r['want']) or (d and r['s']==3 and 10<=i<15)
                                for i,r in enumerate(e)) for e in seq)
        def wins(m):
            return sum(groups[f'{seed}/{f}/{d}']['methods'][m]['correct'] for f in (1,2,3) for d in (0,1))
        checks[seed+'/gain']=wins(MAIN)>max(wins(k) for k in ('strict','first','none'))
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
    print('Checked frozen interventions',doc['keep'])
