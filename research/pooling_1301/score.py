"""Causal decision quality by width, noise, exposure and correction status."""
from pathlib import Path
import sys
import time
from train import ROOT,SEEDS,MAIN,METHODS,truth,read,save,digest


def evaluate(fit,root=ROOT/'results'):
    out={}
    for seed in map(str,SEEDS):
        doc=read(root/(seed+'.json.gz'))
        for key,events in doc['rows'].items():
            w,q,j=key.split('/')
            task=fit[w][int(j)]
            initial={}
            tests=[]
            for i,r in enumerate(events):
                x=r['x']
                stage=i//len(task['order'][0])
                kind='new' if x==task['new'] else 'change' if x==task['change'] else 'old'
                want=truth(task,x,stage)
                if stage==0:
                    initial[x]=r['actions'][MAIN]==want
                tests.append(dict(x=x,stage=stage,kind=kind,want=want,actions=r['actions'],prior=initial[x]))
            out[seed+'/'+key]=tests
    return out


def score(rows,fit):
    groups={}
    checks={}
    for seed in map(str,SEEDS):
        for w in ('4','6','8'):
            for noise in range(3):
                key=f'{seed}/{w}/{noise}'
                tests=[e for j in range(48) for e in rows[key+'/'+str(j)]]
                bins={}
                for stage in range(3):
                    seq=[r for r in tests if r['stage']==stage]
                    bins[str(stage)]={}
                    for m in METHODS:
                        z=dict.fromkeys(('ok','sourceOK','wrong','skip','answerable','forced','novel','retainedLoss','changed','updated'),0)
                        for r in seq:
                            v=r['actions'][m]
                            known=r['actions']['enum'] is not None
                            ok=v==r['want']
                            z['ok' if ok else 'skip' if v is None else 'wrong']+=1
                            z['sourceOK']+=int(ok and r['kind']!='new')
                            z['answerable']+=int(ok and known)
                            z['forced']+=int(not known and v is not None)
                            z['novel']+=int(r['kind']=='new' and v is not None)
                            z['retainedLoss']+=int(r['kind']=='old' and r['prior'] and not ok)
                            z['changed']+=int(r['kind']=='change' and v is not None and not ok)
                            z['updated']+=int(r['kind']!='old' and ok)
                        bins[str(stage)][m]=z
                groups[key]=bins
                if noise<2:
                    a,b=bins['0'],bins['2'][MAIN]
                    z=a[MAIN]
                    checks[key+'/coverage']=100*z['answerable']>=95*a['enum']['ok']
                    checks[key+'/safe']=not(z['wrong'] or z['forced'] or z['novel'] or bins['1'][MAIN]['novel'])
                    checks[key+'/update']=b['updated']==96 and b['retainedLoss']==0
                    if noise==0 and w!='4':
                        checks[key+'/progress']=z['sourceOK']>a['meanFreq']['sourceOK']
                    checks[key+'/gain']=z['sourceOK']>max(a[m]['sourceOK'] for m in ('direct','personal','inverse'))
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
