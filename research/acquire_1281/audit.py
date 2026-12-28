"""Rebuild pairs, answers, parameter changes and predictions with a separate implementation."""
import sys
from pathlib import Path
from collections import Counter
from itertools import combinations
import numpy as np
from train import ROOT,read,BASE,pool,stream


def matrices(texts,source,vocab):
    alpha=source['alphabet']
    w=np.asarray(source['models']['gate']['w'])
    clauses={s for t in texts for s in t[:-1].split('，')}
    tokens={}
    values={}
    for s in clauses:
        c=Counter(s)
        c.update(s[i:i+2] for i in range(len(s)-1))
        tokens[s]=np.array([c[k] for k in vocab],dtype=float)
        values[s]=np.array([s[1:].count(k) for k in alpha]+[1])@w
    splits=[t[:-1].split('，') for t in texts]
    return (np.array([tokens[x]-tokens[y] for x,y in splits]),
            np.array([[values[x],values[y]] for x,y in splits]))


def verify_updates(f,source,h,code,task,order):
    cases=pool()
    texts=[r[0] for r in cases]
    new=sorted({s[i:i+2] for t in texts for s in t[:-1].split('，') for i in range(len(s)-1)}-set(h['vocab']))
    side={}
    for w in new:
        side[w]=[]
        for t in texts:
            a,b=t[:-1].split('，')
            side[w].append(2 if a.count(w)+b.count(w)>1 else int(w in a)-int(w in b))
    expected=[]
    for x,y in combinations(new,2):
        indices=[i for i,v in enumerate(side[x]) if v]
        if len(indices)>=8 and all(a==-b for a,b in zip(side[x],side[y])):
            expected.append(dict(pair=[x,y],indices=indices))
    assert f['groups']==expected and len(expected)==2
    _,z=matrices(texts,source,[])
    records=[]
    for policy in ('active','same','fixed'):
        delta={}
        for k,group in enumerate(expected):
            record=f[policy]['trace'][k]
            if policy=='same':
                assert record is None and not f[policy]['states'][k]
                continue
            admissible=[]
            for i in group['indices']:
                vals=cases[i][1]
                u,v=[vals[int(x.argmax())] for x in z[i]]
                if u!=v and min(u,v)>=0:
                    margin=min(sorted(x)[-1]-sorted(x)[-2] for x in z[i])
                    admissible.append((-margin,i))
            i=record['i']
            if policy=='fixed':
                assert i==group['indices'][0] and record['word'] is None
            else:
                ranks=dict((j,m) for m,j in admissible)
                assert abs(ranks[i]-min(ranks.values()))<1e-10
            t,addr,kind,r=cases[i]
            label=r['normal' if code[kind]=='n' else 'reverse']
            assert record['value']==addr[z[i,0].argmax()]
            assert record['yes']==(addr[label]==record['value'])
            if policy=='active':
                assert record['label']==label
                selected=1 if record['yes'] else -1
                for w in group['pair']:
                    delta[w]=3.0*side[w][i]*selected
                assert delta[record['word']]==3
                records.append((t,label))
            assert delta==f[policy]['states'][k]
    prior,_=stream()
    history=[(r['text'],r[task]) for k in ['old',*order] for r in prior[k]]
    for mode in ('project','replay'):
        batch=records if mode=='project' else records+history
        words={s[i:i+j] for t,y in batch for s in t[:-1].split('，') for j in (1,2) for i in range(len(s)-j+1)}
        vocab=h['vocab']+sorted(words-set(h['vocab']))
        d,z=matrices([t for t,y in batch],source,vocab)
        target=np.eye(3)[[y for t,y in batch]]
        pad=len(vocab)-len(h['vocab'])
        q=np.pad(np.asarray(h['basis']),((0,0),(0,pad)))
        if mode=='project':
            dgrad=d-(d@q.T)@q
        else:
            dgrad=d
        w=np.array(h['w']+[0.]*pad)
        original=w.copy()
        for _ in range(200):
            a=(1+np.tanh((d@w)*.5))*.5
            p=np.exp(z[:,0]*a[:,None]+z[:,1]*(1-a[:,None]))
            p/=p.sum(axis=1)[:,None]
            g=np.sum((p-target)*(z[:,0]-z[:,1]),axis=1)*a*(1-a)
            w-=.8*(g@dgrad)/len(g)
        assert max(abs(w-original-np.array([f[mode].get(k,0.) for k in vocab])))<1e-9


def audit(root):
    fit=read(root/'fit.json')
    scores=read(root/'score.json')
    rows=read(root/'decisions.json.gz')
    heads=read(ROOT.parent/'attention_1279/results/fit.json')
    weights=read(BASE/'fit.json')
    prior=read(BASE/'decisions.json.gz')
    data=rows['data']
    keys=['old','A','B','ATail','BTail','mixA','mixB']
    assert data['old']==[r for k in keys for r in prior['data'][k]]
    assert len(data['old'])==6972 and len(fit)==16
    for part,src in [('say','synA'),('skip','synB')]:
        assert data[part]==prior['data'][src] and len(data[part])==972
        for i,r in enumerate(data[part]):
            tail=[]
            gap=[]
            for s in r['text'][:-1].split('，'):
                cue=s[2]+('说' if part=='say' else '跳过')
                tail.append('关于'+s.removeprefix('这项'+cue)+cue)
                gap.append(s.replace(cue,cue[0]+'直接'+cue[1:]))
            for suffix,pieces in [('Tail',tail),('Gap',gap)]:
                assert data[part+suffix][i]==dict(r,text='，'.join(pieces)+'。')
    checks={}
    for prefix in sorted({n.rsplit('/',1)[0] for n in fit}):
        task,order=prefix.split('/')
        names=[n for n in fit if n.startswith(prefix+'/')]
        assert {n.split('/')[-1] for n in names}=={'nn','nr','rn','rr'}
        src=heads['extended/'+task]
        h=weights[prefix+'/project'][-1]
        for n in names:
            verify_updates(fit[n],src,h,n.split('/')[-1],task,order)
        methods=('raw','active','fixed','same','project','replay')
        changes={}
        for name in names:
            f=fit[name]
            changes[name]={m:({} if m=='raw' else f[m] if m in ('project','replay') else f[m]['states'][-1]) for m in methods}
        vocab=sorted(set(h['vocab'])|{w for m in changes.values() for v in m.values() for w in v})
        base=dict(zip(h['vocab'],h['w']))
        for part,items in data.items():
            d,z=matrices([r['text'] for r in items],src,vocab)
            for name in names:
                code=name.split('/')[-1]
                key=task if part=='old' else 'normal' if code[int(part.startswith('skip'))]=='n' else 'reverse'
                truth=np.array([r[key] for r in items])
                result=rows['outputs'][name][part]
                assert set(result)==set(methods)
                if part=='old':
                    archived=prior['outputs'][prefix+'/project/2']['parts']
                    assert result['raw']['pred']==''.join(archived[k]['pred'] for k in keys)
                for method,delta in changes[name].items():
                    w=np.array([base.get(k,0.)+delta.get(k,0.) for k in vocab])
                    a=(np.tanh(d@w*.5)+1)*.5
                    logits=a[:,None]*z[:,0]+(1-a[:,None])*z[:,1]
                    pred=np.array(list(result[method]['pred']),dtype=int)
                    blocked=method in ('fixed','same') and part not in ('old','sayGap','skipGap')
                    assert result[method]['pending']==('1' if blocked else '0')*len(items)
                    if blocked:
                        assert (pred==2).all()
                    else:
                        assert max(logits.max(axis=1)-logits[np.arange(len(items)),pred])<1e-9
                    wrong=pred!=truth
                    expected=dict(n=len(items),errors=int(wrong.sum()),forced=int((wrong&(truth==2)).sum()),
                        refused=int((wrong&(pred==2)).sum()),quartets=int((~wrong.reshape(-1,4).any(1)).sum()),
                        pending=len(items) if blocked else 0,
                        changed=sum(x!=y for x,y in zip(result[method]['pred'],result['raw']['pred'])))
                    assert scores['groups'][name][part][method]==expected
        count=0
        for name in names:
            g=scores['groups'][name]
            main=[g[k] for k in ('say','skip','sayTail','skipTail')]
            count+=sum(x['raw']['errors'] for x in main)
            checks[name]=(not g['old']['active']['changed'] and not g['old']['active']['errors'] and
                          all(x['active']['quartets']==243 and x['same']['pending']==972 for x in main)
                          and sum(x['fixed']['errors'] for x in main)>0)
        checks[prefix]=count>0
    assert checks==scores['checks'] and scores['keep']==all(checks.values())
    print('Checked new pairs, replies, gradient changes, archived decisions, predictions and metrics.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
