"""Cross all decisions with correction and restoration snapshots."""
from train import ROOT,MAIN,read,save,digest,parent,previous,history,records,segment,terms,clause
from pathlib import Path
import sys
import time
import numpy as np

METHODS=('raw','fixed','shared','exact','contains')
NEW=('novel','neutral')
EXTRA=('extended','quoted')


def tests(prev):
    data=prev.copy()
    for part in ('neutral',*EXTRA):
        items=[]
        for i,r in enumerate(prev['base'][:1944]):
            def make(s):
                plus=s[2]=='要'
                if part=='neutral':
                    span='先了解再' if plus else '在免提模式下'
                elif part=='extended':
                    span='尽量防止' if plus else '轻易忘记'
                else:
                    span='按“'+('防止' if plus else '忘记')+'”栏样式'
                return s[:3]+span+s[3:]
            items.append(dict(r,text='，'.join(make(s) for s in r['text'][:-1].split('，'))+'。'))
        data[part]=items
    return data


def classify(s,rule,spec,base,fit):
    sign=clause(s,spec['weights'],rule)
    if not sign:
        return [0]*len(METHODS)
    span=segment(s,spec['weights'],rule,'local')
    terms0=terms(span)
    def effective(w):
        return int(np.sign(1+sum(w.get(c,0.)*n for c,n in terms0.items())))
    original=effective(base)
    choices={value for key,value in fit['exact'].items() if key in span}
    partial=0 if len(choices)>1 else next(iter(choices),original)
    return [sign*m for m in (original,fit['fixed'].get(span,original),effective(fit['shared']),
                            fit['exact'].get(span,original),partial)]


def predict(rows,keys,spec,theta,fit):
    codes=np.array([[classify(s,spec['rules'][j],spec,theta,fit) for j in spec['adaptive'][-1]]
                    for s in rows],np.int8)
    delta=codes[keys[:,0]]-codes[keys[:,1]]
    side=np.full((len(keys),len(METHODS)),2,np.uint8)
    side[(delta==2).all(1)]=0
    side[(delta==-2).all(1)]=1
    return side


def render(v):
    return (48+v.astype(np.uint8)).tobytes().decode()


def evaluate(fit):
    past=previous('decisions.json.gz')
    states=records(False)
    data=tests(past['data'])
    models=previous('fit.json')
    specs=history('fit.json')
    heads=parent('fit.json')
    outputs={n:{} for n in fit['paths']}
    for part,rows in data.items():
        pairs=[r['text'][:-1].split('，') for r in rows]
        bank=sorted({s for pair in pairs for s in pair})
        index={s:i for i,s in enumerate(bank)}
        keys=np.array([[index[x],index[y]] for x,y in pairs])
        for task in ('normal','reverse'):
            head=heads['extended/'+task]
            x=np.array([[s[1:].count(c) for c in head['alphabet']]+[1] for s in bank])
            contents=(x@np.array(head['models']['gate']['w'])).argmax(1)[keys]
            for name,path in fit['paths'].items():
                if not name.startswith(task+'/'):
                    continue
                base=models[name]['models']['local']
                spec=specs[name.rsplit('/',1)[0]]
                if not any(w[0] in s and w[1] in s for s in bank for w in spec['weights']):
                    raw=past['outputs'][name][part]['local']
                    result={m:raw for m in METHODS}
                else:
                    sides=predict(bank,keys,spec,base,path)
                    result={}
                    for m,s in zip(METHODS,sides.T,strict=True):
                        y=np.where(s==2,2,contents[np.arange(len(rows)),s%2])
                        result[m]=dict(pred=render(y),side=render(s))
                if part in past['data']:
                    assert result['raw']==past['outputs'][name][part]['local']
                outputs[name][part]=result
    return dict(states=states,data=data,outputs=outputs)


def target(name,part,rows):
    task,order,code,action=name.split('/')
    if part in ('one','conflict'):
        return np.full(len(rows),2)
    y=[]
    for i,r in enumerate(rows):
        normal=task=='normal' if part=='old' else (code[(i//972)%2]=='n')!=(part in ('inverse','tail','long','novel','extended'))
        y.append(r['normal' if normal else 'reverse'])
    return np.array(y)


def score(rows,fit):
    states=rows['states']
    truth=np.array([s['truth'] for s in states])
    def costs(key):
        return np.sum(truth[:,:,None]!=np.array([s[key] for s in states])[:,None,:],axis=0)
    current=costs('read')
    stale=costs('initial')
    g={}
    checks={}
    for name,result in rows['outputs'].items():
        totals={}
        for part,methods in result.items():
            gold=target(name,part,rows['data'][part])
            metrics={}
            for method,r in methods.items():
                pred=np.frombuffer(r['pred'].encode(),np.uint8).astype(int)-48
                bad=gold!=pred
                table=np.bincount(gold*3+pred,minlength=9).reshape(3,3)
                errors=int(bad.sum())
                final=int((table*current).sum())
                metrics[method]=dict(n=len(gold),errors=errors,counts=table.tolist(),
                    pending=r['side'].count('2'),forced=int(table[2,:2].sum()),refused=int(table[:2,2].sum()),
                    direction=final,stale=int((table*stale).sum()),masked=errors*len(states)-final,
                    changed=sum(a!=b for a,b in zip(r['pred'],methods['raw']['pred'])))
            totals[part]=metrics
        g[name]=totals
        path=fit['paths'][name]
        def count(m):
            return sum(totals[p][m]['errors'] for p in NEW)
        checks[name]=(all(len(x['trace'])<=4 and x['kept']==[j] for j,x in enumerate(path['worlds']))
                      and not path['tied']['trace'] and len(path['tied']['kept'])==16
                      and all(not v[MAIN]['changed'] for p,v in totals.items() if p not in NEW+EXTRA)
                      and all(not totals[p][MAIN]['pending'] and not totals[p][MAIN]['direction'] for p in NEW)
                      and count(MAIN)==0 and min(count('raw'),count('fixed'))>0)
    return dict(groups=g,checks=checks,keep=all(checks.values()),direction=current.tolist(),stale=stale.tolist())


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    start=time.perf_counter_ns()
    model=read((Path(sys.argv[2]) if len(sys.argv)>1 else ROOT/'results')/'fit.json')
    rows=evaluate(model)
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
    print('Checked moving directions',doc['checks'],doc['keep'])
