"""Separate observable evidence and predictions with privileged generator parameters."""
from pathlib import Path
import sys
import time
from train import read,save,digest,ROOT,SEEDS,MAIN,CASES,tasks,fit_model,Evidence,infer,memory,arrays,np,marginal


def controls(old,new,labels,ids,case):
    p,r=[int(v)/100 for v in case.split('-')]
    k=len(labels)
    out=dict(copy=[],vote=[],informed=[])
    for i in ids:
        s=old[i]
        peers=[v for j,v in new.items() if old[j]==s]
        possible=set(peers)
        out['copy'].append(s)
        out['vote'].append(peers[0] if len(possible)==1 else -1)
        base=np.full(k,p/(k-1))
        base[labels.index(s)]=1-p
        pred=base.copy()
        if len(possible)==1:
            j=labels.index(peers[0])
            left=r*base[j]
            right=(1-r)*base[j]**len(peers)
            pred=(right*base+left*np.eye(k)[j])/(left+right)
        out['informed'].append(labels[int(pred.argmax())] if pred.max()>=.95-1e-12 else -1)
    return out


def evaluate(fit,root=ROOT/'results'):
    rows={}
    for seed in map(str,SEEDS):
        raw=read(root/(seed+'.json.gz'))
        models,trace=fit_model(int(seed))
        assert trace==raw['trace']
        for key,support,gold,flags in tasks(fit['test']):
            rec=raw['records'][key]
            mem=Evidence.restore(rec['state'])
            assert mem.active()==support
            first,latest,labels=arrays(support)
            ids=[i for i in range(len(first)) if i not in latest]
            methods=controls(first,latest,labels,ids,key.split('/')[1])
            probs=infer(mem.active(),models['net'])['p']
            assert probs==rec['full']['net']
            mixture=marginal(first,latest,labels,ids)
            for name,p in [('net',np.array(probs)[ids]),('mix',mixture)]:
                cfg=fit['frozen'][seed][name]
                for suffix,cuts in [('',cfg['two']),('1',cfg['one']),('95',[9500000]*2)]:
                    methods[name+suffix]=[labels[j] if v[j]>=cuts[int(labels[j]!=first[i])] else -1
                                          for v,j,i in zip(p,p.argmax(1),ids)]
            paired=[]
            for i in ids:
                peers=[v for j,v in latest.items() if first[j]==first[i]]
                match=len(peers)==2 and peers[0]==peers[1]!=first[i]
                paired.append(int(flags[i]) if match and key.split('/')[1].endswith('-50') else -1)
            for i in range(len(support)-1,len(first)-1,-1):
                mem.write(None,mem.version,i)
            fresh=memory(support[:len(first)])
            assert fresh.tables==mem.tables and mem.active()==fresh.active() and mem.labels==fresh.labels
            for name,params in models.items():
                assert infer(mem.active(),params)['p']==rec['prior'][name]
            rows[seed+'/'+key]=dict(gold=[gold[i] for i in ids],methods=methods,paired=paired,mixture=mixture.tolist())
    return rows


def score(rows,fit):
    groups={}
    checks={}
    pairs={}
    for key,row in rows.items():
        seed,width,case,task=key.split('/')
        g=groups.setdefault('/'.join((seed,width,case)),{})
        for name,answers in row['methods'].items():
            z=g.setdefault(name,dict(n=0,correct=0,wrong=0,defer=0,cost=0,moved=0,fix=0,loss=0))
            for a,y,old,tag in zip(answers,row['gold'],row['methods']['copy'],row['paired']):
                if tag>=0:
                    item=pairs.setdefault(f'{seed}/{width}/{tag}',{}).setdefault(name,[0,0,0])
                    item[0]+=1
                    item[1]+=int(a==y)
                    item[2]+=int(a>=0 and a!=y)
                z['n']+=1
                z['moved']+=old!=y
                z['loss']+=old==y and a!=y
                if a==y:
                    z['correct']+=1
                    z['fix']+=old!=y
                elif a<0:
                    z['defer']+=1
                    z['cost']+=1
                else:
                    z['wrong']+=1
                    z['cost']+=4
    for seed in map(str,SEEDS):
        for width in fit['test']['widths']:
            prefix=f'{seed}/{width}/'
            for p,r in CASES:
                k=prefix+f'{p}-{r}'
                z=groups[k][MAIN]
                checks[k+'/error']=20*z['wrong']<=z['n']
                if (p,r)==(0,0):
                    checks[k+'/retain']=2*z['correct']>=z['n']
                if (p,r)==(100,100):
                    checks[k+'/fix']=2*z['fix']>=z['n']
            def total(method,field):
                return sum(groups[prefix+f'{p}-{r}'][method][field] for p,r in CASES)
            checks[prefix+'coverage']=5*total(MAIN,'correct')>=total(MAIN,'n')
            checks[prefix+'gain']=total(MAIN,'correct')>total('net1','correct')
            safe=all(20*groups[prefix+f'{p}-{r}']['net95']['wrong']<=groups[prefix+f'{p}-{r}']['net95']['n']
                     for p,r in CASES)
            checks[prefix+'fixed']=not safe or total(MAIN,'correct')>=total('net95','correct')
    return dict(groups=groups,pairs=pairs,checks=checks,keep=all(checks.values()))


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
