"""Compare empirical transfer, strong update baselines and a matched prior."""
from pathlib import Path
import sys
import time
from train import read,save,digest,ROOT,SEEDS,MAIN,CASES,SIMPLE,tasks,fit_model,Evidence,infer,memory,arrays,np


def controls(rows):
    old,new,labels=arrays(rows)
    k=len(labels)
    peers={s:{v for j,v in new.items() if old[j]==s} for s in labels}
    stay=sum(old[j]==v for j,v in new.items())
    moves=len(new)-stay
    shared=all(len(v)<=1 for v in peers.values()) and not stay
    like=np.array([float(not moves),.8**stay*(.2/(k-1))**moves,
        float(shared)*(k-1.)**(-sum(bool(v) for v in peers.values())),
        float(not stay)*(k-1.)**(-moves)])
    results={name:[] for name in (*SIMPLE,'bayes')}
    for j,s in enumerate(old):
        r=new.get(j,-1)
        choices=peers[s]
        results['frozen'].append(s)
        results['latest'].append(r)
        results['pool'].append(s if r in (-1,s) else -1)
        results['patch'].append(new.get(j,s))
        results['propagate'].append(new.get(j,next(iter(choices)) if len(choices)==1 else s))
        if r>=0:
            results['bayes'].append(r)
        else:
            one=np.eye(k)[labels.index(s)]
            other=(1-one)/(k-1)
            donor=np.eye(k)[labels.index(next(iter(choices)))] if len(choices)==1 else other
            p=like@np.array([one,.8*one+.2*other,donor,other])/like.sum()
            results['bayes'].append(labels[int(p.argmax())] if p.max()>=.75-1e-12 else -1)
    return results


def evaluate(fit,root=ROOT/'results'):
    rows={}
    for seed in map(str,SEEDS):
        raw=read(root/(seed+'.json.gz'))
        params,trace=fit_model(int(seed))
        assert trace==raw['trace']
        for key,support,gold in tasks(fit):
            rec=raw['records'][key]
            mem=Evidence.restore(rec['state'])
            assert mem.active()==support and infer(mem.active(),params)==rec['full']
            old,new,_=arrays(support)
            methods=controls(support)
            methods[MAIN]=rec['full']['actions']
            for i in range(len(support)-1,len(old)-1,-1):
                mem.write(None,mem.version,i)
            fresh=memory(support[:len(old)])
            assert fresh.tables==mem.tables and mem.active()==fresh.active() and mem.labels==fresh.labels
            assert infer(mem.active(),params)==rec['prior']==infer(fresh.active(),params)
            rows[seed+'/'+key]=dict(gold=gold,seen=[i in new for i in range(len(old))],methods=methods)
    return rows


def score(rows,fit):
    groups={}
    checks={}
    for key,row in rows.items():
        seed,width,case,task=key.split('/')
        for name,answers in row['methods'].items():
            for a,y,seen,old in zip(answers,row['gold'],row['seen'],row['methods']['frozen']):
                g=groups.setdefault('/'.join((seed,width,case,'seen' if seen else 'held')),{})
                z=g.setdefault(name,dict(n=0,correct=0,wrong=0,defer=0,cost=0,moved=0,
                    fix=0,decline=0,stale=0,loss=0))
                z['n']+=1
                z['moved']+=old!=y
                z['loss']+=old==y and a!=y
                if a==y:
                    z['correct']+=1
                    z['fix']+=old!=y
                elif a<0:
                    z['defer']+=1
                    z['decline']+=old!=y
                    z['cost']+=1
                else:
                    z['wrong']+=1
                    z['stale']+=a==old
                    z['cost']+=4
    for s in map(str,SEEDS):
        for width in fit['widths']:
            prefix=f'{s}/{width}/'
            for c in CASES:
                g=groups[prefix+c+'/held']
                z=g[MAIN]
                checks[prefix+c+'/error']=20*z['wrong']<=z['n']
                if c=='stable':
                    checks[prefix+c+'/keep']=not z['wrong'] and 100*z['correct']>=99*z['n']
                if c=='shared':
                    checks[prefix+c+'/fix']=5*z['fix']>=3*z['moved']>0
                if c=='block':
                    checks[prefix+c+'/cost']=z['cost']<min(z['n'],g['frozen']['cost'])
            def agg(method,metric='cost',stage='held'):
                return sum(groups[prefix+c+'/'+stage][method][metric] for c in (CASES[:4] if stage=='held' else CASES))
            checks[prefix+'simple']=all(agg(MAIN)<agg(m) for m in SIMPLE)
            checks[prefix+'prior']=100*(agg(MAIN)-agg('bayes'))<=3*agg(MAIN,'n')
            checks[prefix+'direct']=100*agg(MAIN,'correct','seen')>=99*agg(MAIN,'n','seen')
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
