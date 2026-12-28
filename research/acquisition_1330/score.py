"""Compare adaptive acquisition and undo with an untouched query set."""
from pathlib import Path
import sys
import time
from train import read,save,digest,ROOT,SEEDS,MAIN,ARMS,CASES,tasks,fit_model,Evidence,predict,memory


def evaluate(fit,root=ROOT/'results'):
    rows={}
    for seed in map(str,SEEDS):
        data=read(root/(seed+'.json.gz'))
        weights,trace=fit_model(int(seed))
        assert trace==data['trace']
        models={'learned':weights['learned']}
        for key,lessons,pool,labels,questions,gold,keys,flags in tasks(fit):
            record=data['records'][key]
            item=dict(gold=gold,initial=record['start']['actions'],flag=flags[16:],
                      seen=[k in keys[:16] for k in keys[32:]],arms={})
            for arm in ARMS:
                z=record[arm]
                order=z['order']
                assert len(set(order))==len(order)==4 and all(0<=i<16 for i in order)
                mem=Evidence.restore(z['state'])
                for n in (4,2,0):
                    if n<4:
                        for j in (n+1,n):
                            prior=mem.version
                            mem.write(None,prior,16+j)
                            state=mem.snapshot()
                            try:
                                mem.write(lessons[0],prior,0)
                            except ValueError:
                                assert mem.snapshot()==state
                            else:
                                raise AssertionError('stale write')
                    active=lessons+[(pool[i],labels[i]) for i in order[:n]]
                    fresh=memory(active)
                    assert fresh.tables==mem.tables and fresh.labels==mem.labels and mem.active()==active
                    expected=z['path'][str(n)] if n else record['start']
                    assert predict(mem,models,questions)==expected==predict(fresh,models,questions)
                    if n:
                        item['arms'][arm+str(n)]=dict(actions=expected['actions'],picked=sum(flags[i] for i in order[:n]))
            rows[seed+'/'+key]=item
    return rows


def score(rows,fit):
    groups={}
    checks={}
    for key,row in rows.items():
        seed,case,_=key.split('/')
        group=groups.setdefault(seed+'/'+case,{})
        paths=dict(start=dict(actions=row['initial'],picked=0),**row['arms'])
        for m,v in paths.items():
            z=group.setdefault(m,dict(n=0,correct=0,wrong=0,defer=0,cost=0,total=0,picked=0,
                flag=0,flag_ok=0,flag_error=0,seen=0,seen_ok=0,repair=0,damage=0))
            z['picked']+=v['picked']
            z['total']+=0 if m=='start' else int(m[-1])
            for p,y,old,f,s in zip(v['actions'],row['gold'],row['initial'],row['flag'],row['seen']):
                z['n']+=1
                z['flag']+=f
                z['seen']+=s
                z['repair']+=int(old!=y and p==y)
                z['damage']+=int(old==y and p!=y)
                if p==y:
                    z['correct']+=1
                    z['flag_ok']+=f
                    z['seen_ok']+=s
                elif p<0:
                    z['defer']+=1
                    z['cost']+=1
                    z['total']+=1
                else:
                    z['wrong']+=1
                    z['flag_error']+=f
                    z['cost']+=4
                    z['total']+=4
    for seed in map(str,SEEDS):
        for case in CASES:
            k=seed+'/'+case
            g=groups[k]
            z=g[MAIN+'4']
            checks[k+'/error']=20*z['wrong']<=z['n']
            checks[k+'/cost']=z['cost']<=g['random4']['cost']
        def sum_cost(method,field='cost'):
            return sum(groups[seed+'/'+c][method][field] for c in CASES)
        checks[seed+'/selection']=sum_cost('info4')<min(sum_cost('entropy4'),sum_cost('random4'))
        checks[seed+'/net']=sum_cost('info4','total')<sum_cost('start')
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
