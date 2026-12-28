"""Keep decisions separated from the binary-feedback learner."""
from train import ROOT,MAIN,read,save,digest,prior,parent,archive,encode,variant,routes
from retention_1280.train import forward
from pathlib import Path
import sys
import time
import numpy as np

PARTS=('old','base','gap','combined','front','back','conflict','inverse')
METHODS=('adjacent','project','near','zero','active','fixed','known')


def tests():
    old=prior('decisions.json.gz')['data']
    data=dict(old=old['old'],base=old['say']+old['skip']+old['sayTail']+old['skipTail'],
              gap=old['sayGap']+old['skipGap'])
    for k in PARTS[3:]:
        data[k]=[variant(r,k,i) for i,key in enumerate(('say','skip')) for r in old[key]]
    return data


def target(name,part,rows):
    task,order,code=name.split('/')
    if part=='conflict':
        return np.full(len(rows),2),np.full(len(rows),2)
    side=[]
    gold=[]
    for i,r in enumerate(rows):
        normal=task=='normal' if part=='old' else (code[(i//972)%2]=='n')!=(part=='inverse')
        side.append((i%2)^int(not normal))
        gold.append(r['normal' if normal else 'reverse'])
    return np.array(gold),np.array(side)


def string(v):
    return ''.join(map(str,v.tolist()))


def decide(sides,content):
    pred=content[np.arange(len(content)),sides.clip(max=1)]
    pred[sides==2]=2
    return dict(pred=string(pred),side=string(sides))


def evaluate(fit):
    data=tests()
    old=prior('fit.json')
    heads=parent('fit.json')
    weights=archive('fit.json')
    out={n:{} for n in fit}
    for prefix in sorted({n.rsplit('/',1)[0] for n in fit}):
        start=weights[prefix+'/project'][-1]
        source=heads['extended/'+prefix.split('/')[0]]
        names=[n for n in fit if n.startswith(prefix+'/')]
        extra=sorted({k for n in names for m in (fit[n]['weights'],old[n]['project']) for k in m}-set(start['vocab']))
        vocab=start['vocab']+extra
        base=np.array(start['w']+[0.]*len(extra))
        for part,rows in data.items():
            texts=[r['text'] for r in rows]
            d,z=encode(texts,vocab,source)
            content=z.argmax(2)
            for n in names:
                spec=fit[n]
                w=spec['weights']
                result={}
                for method,delta in [('adjacent',w),('project',old[n]['project'])]:
                    v=base+np.array([delta.get(token,0.) for token in vocab])
                    logits,a=forward(d,z,v)
                    result[method]=dict(pred=string(logits.argmax(1)),side=string(np.where(a==.5,2,(a<.5).astype(int))))
                applicability={any(pair[0] in s and pair[1] in s for pair in w)
                               for t in texts for s in t[:-1].split('，')}
                assert len(applicability)==1
                if False in applicability:
                    for m in ('near','zero','active','fixed'):
                        result[m]=result['adjacent']
                else:
                    mat=routes(texts,w,spec['rules']+[[-1,False,False,'']])
                    for m,keep in [('near',[-1]),('zero',spec['adaptive'][0]),('active',spec['adaptive'][-1]),
                                   ('fixed',spec['ordered'][-1])]:
                        selected=np.full(len(texts),2)
                        if keep:
                            selected[(mat[:,keep]==2).all(axis=1)]=0
                            selected[(mat[:,keep]==-2).all(axis=1)]=1
                        result[m]=decide(selected,content)
                _,side=target(n,part,rows)
                result['known']=decide(side,content)
                out[n][part]=result
    return dict(data=data,outputs=out)


def score(rows,fit):
    groups={}
    checks={}
    for name,results in rows['outputs'].items():
        g={}
        for part,details in results.items():
            gold,side=target(name,part,rows['data'][part])
            g[part]={}
            for method,r in details.items():
                y=np.array(list(r['pred']),int)
                s=np.array(list(r['side']),int)
                bad=y!=gold
                g[part][method]=dict(n=len(y),errors=int(bad.sum()),forced=int((bad&(gold==2)).sum()),
                    refused=int((bad&(y==2)).sum()),pending=int((s==2).sum()),
                    wrongSide=int(((s<2)&(s!=side)).sum()),quartets=int((~bad.reshape(-1,4).any(1)).sum()))
        for method in METHODS:
            a=results['gap'][method]['pred']
            b=results['inverse'][method]['pred']
            truth,_=target(name,'gap',rows['data']['gap'])
            inv,_=target(name,'inverse',rows['data']['inverse'])
            g['inverse'][method].update(unchanged=sum(x==y for x,y in zip(a,b)),
                both=int(((np.array(list(a),int)==truth)&(np.array(list(b),int)==inv)).sum()))
        groups[name]=g
        def errors(m):
            return sum(g[k][m]['errors'] for k in PARTS[2:6])
        checks[name]=dict(core=not any(g[k][MAIN]['errors']+g[k][MAIN]['pending'] for k in PARTS[:6])
            and g['conflict'][MAIN]['pending']==len(rows['data']['conflict'])
            and g['conflict'][MAIN]['errors']==0 and min(errors(m) for m in ('near','fixed','project'))>0,
            counter=g['inverse'][MAIN]['both']==len(rows['data']['gap']))
    return dict(groups=groups,checks=checks,keep=all(x['core'] and x['counter'] for x in checks.values()))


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
    print('Checked scope transfer',doc['checks'],doc['keep'])
