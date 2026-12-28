"""Evaluate transposition, role conflicts, and unseen synonyms."""
from train import ROOT,read,save,digest,history,archive,parent,encode,segment,terms,clause,MAIN,METHODS
from retention_1280.train import forward
from pathlib import Path
import time
import sys
import numpy as np

EXTRA=('tail','long','quote','one','novel')
FLIP=('inverse','tail','long','novel')


def tests(old):
    data=old.copy()
    for part in EXTRA:
        rows=[]
        for i,r in enumerate(old['base'][:1944]):
            verb='说' if i<972 else '跳过'
            def change(s):
                c=s[2]
                phrase='避免' if c=='要' else '忘了'
                body=s[3+len(verb):]
                if part=='tail':
                    return '关于'+body+c+phrase+verb
                if part=='long':
                    return s[:3]+('尽量' if c=='要' else '轻易')+phrase+verb+body
                if part=='quote':
                    return s[:3]+'按“'+phrase+'”栏样式'+verb+body
                if part=='one':
                    return s[:3]+('避免' if c=='要' else '直接')+verb+body
                return s[:3]+('防止' if c=='要' else '忘记')+verb+body
            rows.append(dict(r,text='，'.join(change(s) for s in r['text'][:-1].split('，'))+'。'))
        data[part]=rows
    return data


def targets(name,part,rows):
    task,order,code,action=name.split('/')
    if part in ('conflict','one'):
        return np.full(len(rows),2),np.full(len(rows),2)
    gold=[]
    wanted=[]
    for i,r in enumerate(rows):
        direct=task=='normal' if part=='old' else (code[(i//972)%2]=='n')!=(part in FLIP)
        gold.append(r['normal' if direct else 'reverse'])
        wanted.append((i%2)^int(not direct))
    return np.array(gold),np.array(wanted)


def role(s,spec,rule,m,theta):
    base=clause(s,spec['weights'],rule)
    if not base or not theta:
        return base
    x=terms(segment(s,spec['weights'],rule,m))
    adj=sum(theta.get(k,0.)*v for k,v in x.items())
    value=base+adj if m=='add' else base*(1+adj)
    return 1 if value>0 else -1 if value<0 else 0


def strings(v):
    return ''.join(map(str,v.tolist()))


def evaluate(fit):
    prior=history('decisions.json.gz')
    data=tests(prior['data'])
    heads=parent('fit.json')
    gates=archive('fit.json')
    rules=history('fit.json')
    result={name:{} for name in fit}
    for part,rows in data.items():
        texts=[r['text'] for r in rows]
        pieces=[s for t in texts for s in t[:-1].split('，')]
        bank=sorted(set(pieces))
        loc={s:i for i,s in enumerate(bank)}
        idx=np.array([loc[s] for s in pieces]).reshape(-1,2)
        for prefix in ('normal/AB','normal/BA','reverse/AB','reverse/BA'):
            source=heads['extended/'+prefix.split('/')[0]]
            gate=gates[prefix+'/project'][-1]
            d,z=encode(texts,gate['vocab'],source)
            content=z.argmax(2)
            for name in fit:
                if not name.startswith(prefix+'/'):
                    continue
                old=name.rsplit('/',1)[0]
                spec=rules[old]
                has={any(k[0] in s and k[1] in s for k in spec['weights']) for s in bank}
                assert len(has)==1
                out={}
                if False in has:
                    logits,a=forward(d,z,np.asarray(gate['w']))
                    raw=dict(pred=strings(logits.argmax(1)),side=strings(np.where(a==.5,2,(a<.5).astype(int))))
                    out={m:raw for m in METHODS}
                else:
                    for m,theta in fit[name]['models'].items():
                        codes=np.array([[role(s,spec,spec['rules'][j],m,theta) for j in spec['adaptive'][-1]]
                                        for s in bank],dtype=np.int8)
                        diff=codes[idx[:,0]]-codes[idx[:,1]]
                        sel=np.full(len(rows),2)
                        sel[(diff==2).all(axis=1)]=0
                        sel[(diff==-2).all(axis=1)]=1
                        y=content[np.arange(len(rows)),sel%2]
                        y[sel==2]=2
                        out[m]=dict(pred=strings(y),side=strings(sel))
                if part not in EXTRA:
                    assert out['frozen']==prior['outputs'][old][part]['active']
                result[name][part]=out
    return dict(data=data,outputs=result)


def score(rows,fit):
    groups={}
    checks={}
    for name,outputs in rows['outputs'].items():
        g={}
        for part,details in outputs.items():
            gold,want=targets(name,part,rows['data'][part])
            g[part]={}
            for m,rec in details.items():
                y=np.frombuffer(rec['pred'].encode(),np.uint8)-48
                s=np.frombuffer(rec['side'].encode(),np.uint8)-48
                bad=y!=gold
                g[part][m]=dict(n=len(y),errors=int(bad.sum()),forced=int((bad&(gold==2)).sum()),
                    refused=int((bad&(y==2)).sum()),pending=int((s==2).sum()),
                    wrongSide=int(((s!=2)&(s!=want)).sum()),quartets=int((~bad.reshape(-1,4).any(1)).sum()),
                    flips=int((y[::2]!=y[1::2]).sum()),say=int(bad[:972].sum()) if len(y)==1944 else None,
                    skip=int(bad[972:].sum()) if len(y)==1944 else None)
        groups[name]=g
        checks[name]=all(not g[p][MAIN]['errors'] and g[p][MAIN]['pending']==(
            g[p][MAIN]['n'] if p in ('one','conflict') else 0) for p in g if p!='novel')
    for action in ('say','skip'):
        def total(m):
            return sum(g[p][m]['errors'] for n,g in groups.items() if n.endswith('/'+action)
                       for p in ('inverse','tail','long','quote'))
        checks[action]=total(MAIN)<min(total('whole'),total('frozen'))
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
    print('Checked modifier transfer',doc['checks'],doc['keep'])
