"""Track the decisions restored by editing just one answer."""
from pathlib import Path
import time
import sys
from train import (read,save,digest,ROOT,SEEDS,MAIN,np,prior,teacher,universe,filter_history,recall)


def evaluate(fit,root=ROOT/'results'):
    rows={}
    for seed in map(str,SEEDS):
        steps=read(root/(seed+'.json.gz'))['steps']
        old=prior(seed+'.json.gz')['rows']['14'][:4]
        for j in range(8):
            t=fit[j//2]
            bank,test=universe(t,old[j//2]['mass'])
            sim=[]
            prev=[]
            issues=0
            log=[]
            for i,s in enumerate(steps):
                k=s['destinations'][j]
                if k is not None:
                    if i<12:
                        sim.append(s['values'][j])
                    else:
                        sim[k]=s['values'][j]
                n=len(sim)
                r=s['reads'][j]
                z=np.asarray(r['score']).sum(1).argmax(1).tolist()[:n]
                issues+=int(z!=sim)+int(z!=r['reverse'][:n])+int(max(r['scoreGap'],r['coverGap'])>1e-6)
                issues+=sum(sum(c)<=1.98 for c in r['coverage'][:n])
                issues+=sum(z[u]!=v for u,v in enumerate(prev) if k!=u)
                issues+=sum(x['rank']!=n or max(x['current'],x['spill'])>1e-6 for x in (s['stats'][j] or {}).values())
                issues+=int(k is None and s['before'][j]!=s['after'][j])
                if 12<=i<20 and k is not None:
                    live,_=filter_history(bank,s['asked'][j],z)
                    log.append([s['asked'][j][k],s['values'][j],len(live)])
                if i==20:
                    current=z[:]
                prev=z
            base=steps[19]['snapshot'][j]
            old_log=old[j//2]['events']['joint']['swap' if j%2 else 'flip']
            match=old_log['log']==log and all(old_log[k]==base[k] for k in ('now','live'))
            sets=steps[20]['asked'][j]
            first,_=filter_history(bank,sets[:1],current[:1])
            alt,changed=filter_history(bank,sets,current,True)
            views=dict(before=base['now'],corrected=steps[20]['snapshot'][j]['now'],
                       after=steps[-1]['snapshot'][j]['now'],first=recall(test,first),rewrite=recall(test,alt))
            same=all(s['snapshot'][j]==base and s['after'][j]==steps[19]['after'][j] for s in steps[20:])
            rows[seed+'/'+str(j)]=dict(views=views,gold=teacher(t)[1],match=match,issues=issues,same=same,
                newPath=changed!=[k for k in sets if k is not None],asked=len(log),
                extra=sum(s['destinations'][j] is not None for s in steps[21:]))
    return rows


def score(rows,fit):
    groups={}
    checks={}
    for key,r in rows.items():
        y=r['gold']
        variants={}
        for name,answers in r['views'].items():
            variants[name]=dict(correct=sum(x==a for x,a in zip(answers,y)),
                wrong=sum(x>=0 and x!=a for x,a in zip(answers,y)),skip=answers.count(-4))
        groups[key]=dict(valid=sum(a>=0 for a in y),variants=variants,**{k:v for k,v in r.items() if k not in ('views','gold')})
        checks[key+'/state']=r['issues']==0 and r['match']
        if int(key[-1])%2:
            checks[key+'/fixed']=r['same'] and not r['extra']
        else:
            a,b,c=[variants[m] for m in ('first',MAIN,'after')]
            checks[key+'/gain']=a['correct']<=b['correct']<=c['correct'] and not (b['wrong']+c['wrong'])
    for seed in map(str,SEEDS):
        subset=[groups[seed+'/'+str(j)] for j in range(0,8,2)]
        def total(m,k='correct'):
            return sum(g['variants'][m][k] for g in subset)
        checks[seed+'/effect']=total(MAIN)>total('first') and total(MAIN,'wrong')<total('before','wrong')
        checks[seed+'/cover']=20*total('after')>=19*sum(g['valid'] for g in subset)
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
