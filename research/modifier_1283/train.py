"""Learn a signed modifier from whole-sentence binary answers."""
from pathlib import Path
import sys
import time
import re
import numpy as np
from collections import Counter
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from scope_1282.train import stream,parent,archive,encode,read,save,digest,clause

MAIN='local'
METHODS=('local','unfiltered','whole','add','frozen')


def history(file):
    base=ROOT.parent/'scope_1282/results'
    assert digest(base/file)==read(base/'records.json')[file]
    return read(base/file)


def material(action,code):
    old,addresses=stream()
    r=old['old'][28]
    content=[s[2:] for s in r['text'][:-1].split('，')]
    labels=[r['normal'],r['reverse']]
    pos=(action=='say')==(code[int(action=='skip')]=='n')
    verb='说' if action=='say' else '跳过'
    rows=[]
    for k,(mark,negative) in enumerate([('要','避免'),('别','忘了')]):
        for j in range(2):
            a,b=content[::1-2*j]
            pieces=['这项'+mark+'直接'+verb+a,'这项'+mark+negative+verb+b]
            target=int((mark=='要')!=pos)
            if k==j:
                pieces.reverse()
            rows.append(('，'.join(pieces)+'。',addresses[2*k+j],labels[j^target]))
    return rows


def terms(text):
    counts=Counter(text)
    counts.update(text[i:i+2] for i in range(len(text)-1))
    return counts


def segment(s,weights,rule,method):
    if method=='whole':
        return s
    marks={word[0] for word in weights}
    i=next(i for i,c in enumerate(s) if c in marks)
    span=s[i+1:]
    if rule[2] or method!='unfiltered':
        span=re.sub('“[^”]*”',lambda m:' '*len(m[0]),span)
    positions=[j for j,c in enumerate(span) if s[i]+c in weights]
    stop=positions[-1 if rule[1] else 0]
    return s[i+1:i+1+stop] if method=='unfiltered' else span[:stop].replace(' ','')


def learn(texts,left,spec,method):
    if method=='frozen':
        return {}
    rows=[]
    for t,answer in zip(texts,left):
        for j,s in enumerate(t[:-1].split('，')):
            keys=set()
            for idx in spec['adaptive'][-1]:
                rule=spec['rules'][idx]
                sign=clause(s,spec['weights'],rule)
                raw=segment(s,spec['weights'],rule,method)
                keys.add((sign,raw))
            assert len(keys)==1
            sign,raw=keys.pop()
            rows.append((terms(raw),sign,1 if (j==0)==answer else -1))
    vocab=sorted({word for c,_,_ in rows for word in c})
    x=np.array([[c[w] for w in vocab] for c,_,_ in rows],float)
    base=np.array([s for _,s,_ in rows])
    y=np.array([a for _,_,a in rows])
    if method!='add':
        x*=base[:,None]
    w=np.zeros(len(vocab))
    for _ in range(120):
        margin=y*(base+x@w)
        w+=.25*x.T@(y/(1+np.exp(margin)))/len(y)
    return dict(zip(vocab,w.tolist()))


def interact(texts,addresses,reply,source,spec):
    _,z=encode(texts,[],source)
    trace=[]
    choices=[]
    for i,(addr,scores) in enumerate(zip(addresses,z)):
        l,r=[addr[int(v.argmax())] for v in scores]
        if min(l,r)<0 or l==r:
            raise ValueError('no distinct concrete alternatives')
        answer=reply(i,l)
        trace.append([i,l,answer])
        choices.append(answer)
    return dict(trace=trace,models={m:learn(texts,choices,spec,m) for m in METHODS})


def train():
    previous=history('fit.json')
    heads=parent('fit.json')
    result={}
    for name,spec in previous.items():
        task,order,code=name.split('/')
        for action in ('say','skip'):
            lessons=material(action,code)
            def reply(i,v):
                _,addr,y=lessons[i]
                return v==addr[y]
            result[name+'/'+action]=interact([t for t,a,y in lessons],[a for t,a,y in lessons],
                reply,heads['extended/'+task],spec)
    return result


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    before=time.perf_counter_ns()
    result=train()
    duration=time.perf_counter_ns()-before
    if len(sys.argv)==1:
        assert result==read(ROOT/'results/fit.json')
    else:
        save(Path(sys.argv[1]),'fit.json',result)
        save(Path(sys.argv[1]),'fit-time.json',dict(ns=duration))
    print('Locked modifier models',len(result))
