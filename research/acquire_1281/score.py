"""Apply each locked change without exposing transfer rows during training."""
from train import ROOT,MAIN,read,save,digest,parent,archive,encode
from retention_1280.train import forward
from pathlib import Path
import sys
import time
import numpy as np

PARTS=('old','say','skip','sayTail','skipTail','sayGap','skipGap')
METHODS=('raw','active','fixed','same','project','replay')


def tests():
    data=archive('decisions.json.gz')['data']
    rows={'old':sum((data[k] for k in ('old','A','B','ATail','BTail','mixA','mixB')),[])}
    for name,k,n in [('say','synA',2),('skip','synB',3)]:
        rows[name]=data[k]
        for suffix in ('Tail','Gap'):
            def transform(s):
                if suffix=='Tail':
                    return '关于'+s[2+n:]+s[2:2+n]
                return s[:3]+'直接'+s[3:]
            rows[name+suffix]=[dict(r,text='，'.join(map(transform,r['text'][:-1].split('，')))+'。')
                               for r in data[k]]
    return rows


def evaluate(fit):
    src=parent('fit.json')
    weights=archive('fit.json')
    rows=tests()
    outputs={k:{} for k in fit}
    for prefix in sorted({k.rsplit('/',1)[0] for k in fit}):
        start=weights[prefix+'/project'][-1]
        source=src['extended/'+prefix.split('/')[0]]
        names=[k for k in fit if k.startswith(prefix+'/')]
        pairs=[v['pair'] for v in fit[names[0]]['groups']]
        changes={}
        for name in names:
            f=fit[name]
            changes[name]=dict(raw={},project=f['project'],replay=f['replay'],
                               **{k:f[k]['states'][-1] for k in ('active','fixed','same')})
        extra=sorted(({w for m in changes.values() for delta in m.values() for w in delta}|
                      {w for pair in pairs for w in pair})-set(start['vocab']))
        vocab=start['vocab']+extra
        base=np.pad(np.array(start['w']),(0,len(extra)))
        for part,items in rows.items():
            d,z=encode([r['text'] for r in items],vocab,source)
            for name in names:
                outputs[name][part]={}
                for method,delta in changes[name].items():
                    w=base+np.array([delta.get(k,0.) for k in vocab])
                    logits,_=forward(d,z,w)
                    y=logits.argmax(1)
                    pending=np.zeros(len(y),bool)
                    if method in ('active','fixed','same'):
                        for a,b in pairs:
                            if a not in delta:
                                pending|=(d[:,vocab.index(a)]*d[:,vocab.index(b)]<0)
                        y[pending]=2
                    outputs[name][part][method]=dict(pred=''.join(map(str,y.tolist())),
                        pending=''.join(map(str,pending.astype(int).tolist())))
    return dict(data=rows,outputs=outputs)


def score(rows,fit):
    groups={}
    checks={}
    for name,results in rows['outputs'].items():
        task,order,choice=name.split('/')
        g={}
        for part,cases in results.items():
            key=task if part=='old' else ('normal' if choice[int(part.startswith('skip'))]=='n' else 'reverse')
            truth=[r[key] for r in rows['data'][part]]
            g[part]={}
            for method,d in cases.items():
                pred=list(map(int,d['pred']))
                wrong=[i for i,(v,y) in enumerate(zip(pred,truth,strict=True)) if v!=y]
                g[part][method]=dict(n=len(pred),errors=len(wrong),forced=sum(truth[i]==2 for i in wrong),
                    refused=sum(pred[i]==2 for i in wrong),quartets=len(pred)//4-len({i//4 for i in wrong}),
                    pending=d['pending'].count('1'),changed=sum(a!=b for a,b in zip(d['pred'],cases['raw']['pred'])))
        groups[name]=g
        checks[name]=(sum(v is not None for v in fit[name]['active']['trace'])<=2 and
            not fit[name]['same']['states'][-1] and not g['old']['active']['changed'] and
            not any(g[k]['active']['errors']+g[k]['active']['pending'] for k in PARTS[:5]) and
            sum(g[k]['fixed']['errors'] for k in PARTS[1:5])>0 and
            all(g[k]['same']['pending']==g[k]['same']['n'] for k in PARTS[1:5]))
    for prefix in sorted({name.rsplit('/',1)[0] for name in fit}):
        checks[prefix]=sum(groups[n][k]['raw']['errors'] for n in fit if n.startswith(prefix+'/') for k in PARTS[1:5])>0
    return dict(groups=groups,checks=checks,keep=all(checks.values()))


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
    print('Checked binary transfer',doc['checks'],doc['keep'])
