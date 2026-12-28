"""Check target semantics, all four replies, parameter fits and evaluation independently."""
from pathlib import Path
from collections import Counter
import sys
import re
import numpy as np
from train import ROOT,read,history,parent,material


def vector(s):
    return Counter(list(s)+[a+b for a,b in zip(s,s[1:])])


def check_training(name,rec,spec,src):
    code,action=name.split('/')[-2:]
    examples=material(action,code)
    known=[]
    for i,(text,addr,y) in enumerate(examples):
        left,right=text[:-1].split('，')
        labels=[]
        correct=[]
        for s in (left,right):
            base=spec['weights'][s[2]+s[5]]>0
            correct.append(base==(s[3:5]=='直接'))
            assert s[3:5] in ('直接','避免','忘了')
            labels.append(0 if any(v in s for v in ('上次','上回','最近一次')) else 1)
            counts=[s[1:].count(c) for c in src['alphabet']]+[1]
            assert np.argmax(np.asarray(counts)@src['models']['gate']['w'])==labels[-1]
            known.append((s,base,correct[-1]))
        assert sum(correct)==1 and set(labels)=={0,1} and addr[0]!=addr[1]
        assert y==labels[correct.index(True)]
        assert rec['trace'][i]==[i,addr[labels[0]],correct[0]]
    for method,weights in rec['models'].items():
        if method=='frozen':
            assert not weights
            continue
        bags=[vector(s if method=='whole' else s[3:5]) for s,_,_ in known]
        assert set(weights)=={v for b in bags for v in b}
        x=np.array([[bag[k] for k in weights] for bag in bags],float)
        base=np.array([1 if p else -1 for s,p,y in known])
        target=np.array([int(y) for s,p,y in known])
        factor=base if method!='add' else np.ones(8)
        w=np.zeros(len(weights))
        for _ in range(120):
            p=0.5+0.5*np.tanh((base+factor*(x@w))/2)
            w+=((target-p)*factor)@x/32
        assert np.max(abs(w-np.array(list(weights.values()))))<1e-10


def rebuild(data,ref):
    for k,v in ref.items():
        assert data[k]==v
    for i,row in enumerate(ref['base'][:1944]):
        verb='说' if i<972 else '跳过'
        chunks={k:[] for k in ('tail','long','quote','one','novel')}
        for s in row['text'][:-1].split('，'):
            c=s[2]
            body=s.removeprefix('这项'+c+verb)
            w='避免' if c=='要' else '忘了'
            chunks['tail'].append('关于'+body+c+w+verb)
            chunks['long'].append(s.replace(verb,('尽量避免' if c=='要' else '轻易忘了')+verb))
            chunks['quote'].append(s.replace(verb,'按“'+w+'”栏样式'+verb))
            chunks['one'].append(s.replace(verb,('避免' if c=='要' else '直接')+verb))
            chunks['novel'].append(s.replace(verb,('防止' if c=='要' else '忘记')+verb))
        for k,v in chunks.items():
            assert data[k][i]==dict(row,text='，'.join(v)+'。')


def value(s,spec,rule,method,weights):
    width,last,omit,neg=rule
    assert width==-1
    mark=re.search('[要别]',s)
    start=mark.end()
    left=s[start-1]
    phrase=s[start:]
    positions=[]
    quoted=False
    for i,c in enumerate(phrase):
        if c=='“':
            quoted=True
        if c=='”':
            quoted=False
        if c in '说跳' and not (quoted and omit):
            positions.append(i)
    offset=positions[-1 if last else 0]
    positive=(spec['weights'][left+phrase[offset]]>0)^(s[start-2]==neg)
    span=phrase[:offset]
    if method=='whole':
        raw=s
    elif method=='unfiltered':
        raw=span
    else:
        raw=re.sub('“[^”]*”','',span)
    change=sum(weights.get(c,0.)*v for c,v in vector(raw).items())
    score=change+(1 if positive else -1) if method=='add' else (1+change)*(1 if positive else -1)
    return int(np.sign(score))


def audit(root):
    fit=read(root/'fit.json')
    doc=read(root/'score.json')
    results=read(root/'decisions.json.gz')
    old=history('decisions.json.gz')
    specs=history('fit.json')
    heads=parent('fit.json')
    data=results['data']
    rebuild(data,old['data'])
    assert len(fit)==32 and set(fit)==set(doc['groups'])==set(results['outputs'])
    assert set(fit)=={n+'/'+a for n in specs for a in ('say','skip')}
    checks={n:True for n in fit}
    for name,f in fit.items():
        src=heads['extended/'+name.split('/')[0]]
        check_training(name,f,specs[name.rsplit('/',1)[0]],src)
    for part,rows in data.items():
        pairs=[r['text'][:-1].split('，') for r in rows]
        bank=sorted({s for pair in pairs for s in pair})
        ids={s:i for i,s in enumerate(bank)}
        ix=np.array([[ids[x],ids[y]] for x,y in pairs])
        for task in ('normal','reverse'):
            src=heads['extended/'+task]
            features=np.array([[s[1:].count(c) for c in src['alphabet']]+[1] for s in bank])
            content=(features@np.asarray(src['models']['gate']['w'])).argmax(1)[ix]
            for name in fit:
                if not name.startswith(task+'/'):
                    continue
                old_name=name.rsplit('/',1)[0]
                spec=specs[old_name]
                code=old_name.split('/')[-1]
                expected=np.full(len(rows),2)
                targets=expected.copy()
                if part not in ('conflict','one'):
                    flags=[(task=='normal' if part=='old' else code[(i//972)%2]=='n') for i in range(len(rows))]
                    if part in ('tail','long','novel','inverse'):
                        flags=[not b for b in flags]
                    expected=np.array([r['normal'] if b else r['reverse'] for b,r in zip(flags,rows)])
                    targets=np.array([int(b!=(i%2==0)) for i,b in enumerate(flags)])
                for method,theta in fit[name]['models'].items():
                    r=results['outputs'][name][part][method]
                    y=np.frombuffer(r['pred'].encode(),np.uint8)-48
                    side=np.frombuffer(r['side'].encode(),np.uint8)-48
                    if part=='old' or (method=='frozen' and part in old['data']):
                        assert r==old['outputs'][old_name][part]['active']
                    else:
                        ans=np.zeros((len(rows),2),int)
                        for j in spec['adaptive'][-1]:
                            v=np.array([value(s,spec,spec['rules'][j],method,theta) for s in bank])[ix]
                            ans+=(v==1)&(v[:,::-1]==-1)
                        want=np.full(len(rows),2)
                        for pos in (0,1):
                            want[ans[:,pos]==len(spec['adaptive'][-1])]=pos
                        assert np.array_equal(want,side)
                        assert np.array_equal(np.where(want==2,2,content[np.arange(len(rows)),want%2]),y)
                    bad=y!=expected
                    right_groups=(~bad.reshape(-1,4).any(1)).sum()
                    metrics=dict(n=len(y),errors=int(sum(bad.tolist())),forced=int(((y<2)&(expected==2)).sum()),
                                 refused=int(((expected<2)&(y==2)).sum()),pending=int((side==2).sum()),
                                 wrongSide=int(((side!=2)&(side!=targets)).sum()),quartets=int(right_groups),
                                 flips=int(np.count_nonzero(y[1::2]-y[::2])),
                                 say=int(bad[:972].sum()) if len(y)==1944 else None,
                                 skip=int(bad[972:].sum()) if len(y)==1944 else None)
                    assert metrics==doc['groups'][name][part][method]
                    if method=='local' and part!='novel':
                        if bad.any() or not np.array_equal(side==2,targets==2):
                            checks[name]=False
    for action in ('say','skip'):
        totals=Counter()
        for name,g in doc['groups'].items():
            if name.endswith('/'+action):
                for k in ('inverse','quote','tail','long'):
                    totals.update({m:v['errors'] for m,v in g[k].items()})
        checks[action]=min(totals['frozen'],totals['whole'])>totals['local']
    assert doc['checks']==checks and doc['keep']==all(checks.values())
    print('Checked feedback, signed gradients, unseen actions, quote scope, retention and scoring.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
