"""Rebuild transformations, proposals, branch outcomes and test decisions."""
from pathlib import Path
from itertools import product
from collections import Counter
import re
import sys
import numpy as np
from train import ROOT,read,parent,archive,prior,school


def signs(s,w,rule):
    width,end,ignore,flip=rule
    positions=[j for j,c in enumerate(s) if c in {p[0] for p in w}]
    if not positions:
        return 0
    j=positions[0]
    text=s[j+1:] if width<0 else s[j+1:j+2+width]
    if ignore:
        text=re.sub(r'“[^”]*(?:”|$)','',text)
    eligible=[s[j]+c for c in text if s[j]+c in w]
    if not eligible:
        return 0
    value=w[eligible[-1] if end else eligible[0]]
    return 1 if (value>0)^(j>0 and s[j-1]==flip) else -1


def inputs(texts,vocab,src):
    split=[s[:-1].split('，') for s in texts]
    bank={s for pair in split for s in pair}
    values={}
    features={}
    for s in bank:
        vec=Counter(s)
        vec.update(s[j:j+2] for j in range(len(s)-1))
        features[s]=np.array([vec[c] for c in vocab],float)
        bag=[s[1:].count(c) for c in src['alphabet']]+[1]
        values[s]=np.array(bag)@np.array(src['models']['gate']['w'])
    z=np.array([[values[a],values[b]] for a,b in split])
    d=np.array([features[a]-features[b] for a,b in split])
    return split,z,d


def check_fit(spec,code,source):
    items=school()
    texts=[r['text'] for r,_,_ in items]
    split,z,_=inputs(texts,[],source)
    assert len(texts)==40 and len(set(texts))==40
    assert spec['rules']==[list(v) for v in product([0,2,-1],[False,True],[False,True],['','不','项'])]
    matrix=[]
    answers=[]
    for i,(r,addr,k) in enumerate(items):
        x,y=split[i]
        votes=[]
        for rule in spec['rules']:
            a,b=signs(x,spec['weights'],rule),signs(y,spec['weights'],rule)
            votes.append(addr[int(z[i,int(b>a)].argmax())] if a*b==-1 else None)
        matrix.append(votes)
        answers.append(addr[r['normal' if code[k]=='n' else 'reverse']])
    for policy,states in [('active','adaptive'),('fixed','ordered')]:
        pool=set(range(len(spec['rules'])))
        path=[sorted(pool)]
        trace=[]
        for t in range(4 if policy=='active' else len(spec['active'])):
            if policy=='active':
                options=[]
                for i,row in enumerate(matrix):
                    counts=Counter(row[j] for j in pool)
                    for v,n in counts.items():
                        if v is not None and n<len(pool):
                            options.append((abs(2*n-len(pool)),i,v))
                if not options:
                    break
                _,idx,val=min(options)
            else:
                idx,val=t,items[t][1][0]
            yes=answers[idx]==val
            trace.append([idx,val,yes])
            pool={j for j in pool if (matrix[idx][j]==val)==yes}
            path.append(sorted(pool))
        assert spec[policy]==trace and spec[states]==path


def check_text(data,prev):
    assert data['old']==prev['old'] and data['base']==prev['say']+prev['skip']+prev['sayTail']+prev['skipTail']
    assert data['gap']==prev['sayGap']+prev['skipGap']
    for j,r in enumerate(data['base'][:1944]):
        verb,other=('说','跳过') if j<972 else ('跳过','说')
        t=r['text']
        assert data['combined'][j]==dict(r,text=t.replace('别','不要').replace(verb,'马上'+verb))
        assert data['front'][j]==dict(r,text=t.replace(verb,'按“'+other+'”栏样式'+verb))
        ext='（参照“'+other+'”栏）'
        assert data['back'][j]==dict(r,text=t.replace('，',ext+'，').replace('。',ext+'。'))
        assert data['conflict'][j]==dict(r,text=t.replace('别','要'))
        assert data['inverse'][j]==dict(r,text=t.replace('别','别忘了').replace('要','要避免'))


def audit(root):
    fit=read(root/'fit.json')
    result=read(root/'decisions.json.gz')
    data=result['data']
    doc=read(root/'score.json')
    old=prior('decisions.json.gz')
    weights=prior('fit.json')
    base=archive('fit.json')
    heads=parent('fit.json')
    check_text(data,old['data'])
    assert set(fit)==set(result['outputs'])==set(doc['groups'])==set(weights)
    assert set(data)==set('old base gap front back conflict combined inverse'.split())
    checks={}
    for prefix in sorted({n.rsplit('/',1)[0] for n in fit}):
        task=prefix.split('/')[0]
        src=heads['extended/'+task]
        initial=base[prefix+'/project'][-1]
        names=[n for n in fit if n.startswith(prefix+'/')]
        mult={n:dict(adjacent=weights[n]['active']['states'][-1],project=weights[n]['project']) for n in names}
        for n in names:
            assert fit[n]['weights']==mult[n]['adjacent']
            check_fit(fit[n],n.split('/')[-1],src)
        start=dict(zip(initial['vocab'],initial['w']))
        vocab=sorted(set(start)|{w for n in names for x in mult[n].values() for w in x})
        for part,rows in data.items():
            split,z,d=inputs([r['text'] for r in rows],vocab,src)
            clauses=set(s for x in split for s in x)
            indices=np.arange(len(rows))
            for n in names:
                code=n.split('/')[-1]
                f=fit[n]
                predictions=result['outputs'][n][part]
                summary=doc['groups'][n][part]
                assert set(predictions)==set(summary)==set('adjacent project near zero active fixed known'.split())
                ref=[(task=='normal' if part=='old' else code[(i//972)%2]=='n') for i in indices]
                if part=='inverse':
                    ref=[not a for a in ref]
                truth=np.array([2 if part=='conflict' else r['normal' if flag else 'reverse'] for r,flag in zip(rows,ref)])
                side=np.array([2 if part=='conflict' else int(flag!=(i%2==0)) for i,flag in enumerate(ref)])
                if part!='old':
                    rules=f['rules']+[[-1,False,False,'']]
                    cs={s:np.array([signs(s,f['weights'],r) for r in rules]) for s in clauses}
                    a=np.array([cs[x] for x,y in split])
                    b=np.array([cs[y] for x,y in split])
                    valid=np.where(a*b==-1,(a<0).astype(int),2)
                for m,r in predictions.items():
                    pred=np.array(list(r['pred']),int)
                    sel=np.array(list(r['side']),int)
                    if part=='old' and m!='known':
                        assert r['pred']==old['outputs'][n]['old']['project' if m=='project' else 'active']['pred']
                    if m in mult[n] or (part=='old' and m!='known'):
                        delta=mult[n].get(m,mult[n]['adjacent'])
                        v=np.array([start.get(c,0.)+delta.get(c,0.) for c in vocab])
                        margin=d@v
                        alpha=.5+.5*np.tanh(.5*margin)
                        logits=alpha[:,None]*z[:,0]+(1-alpha[:,None])*z[:,1]
                        assert max(logits.max(1)-logits[indices,pred])<1e-9
                        assert np.all((abs(margin)<1e-10)|(sel==(margin<0).astype(int)))
                    else:
                        if m=='known':
                            want=side
                        else:
                            use={'near':[-1],'zero':f['adaptive'][0],'active':f['adaptive'][-1],
                                 'fixed':f['ordered'][-1]}[m]
                            want=np.full(len(rows),2)
                            if use:
                                p=valid[:,use]
                                same=p.min(1)==p.max(1)
                                want[same]=p[same,0]
                        assert np.array_equal(sel,want)
                        assert (pred[sel==2]==2).all()
                        logits=z[indices,sel%2]
                        assert np.all((sel==2)|(logits.max(1)-logits[indices,pred]<1e-9))
                    wrong=pred!=truth
                    metrics=dict(n=len(rows),errors=int(wrong.sum()),forced=int((wrong&(truth==2)).sum()),
                                 refused=int((wrong&(pred==2)).sum()),pending=int((sel==2).sum()),
                                 wrongSide=int(((sel!=side)&(sel!=2)).sum()),
                                 quartets=len(rows)//4-len(set(np.flatnonzero(wrong)//4)))
                    if part=='inverse':
                        gap=result['outputs'][n]['gap'][m]['pred']
                        other=np.array([r['reverse' if flag else 'normal'] for r,flag in zip(rows,ref)])
                        metrics.update(both=int(((np.array(list(gap),int)==other)&~wrong).sum()),
                                       unchanged=sum(a1==b1 for a1,b1 in zip(gap,r['pred'])))
                    assert metrics==summary[m]
    for n,g in doc['groups'].items():
        exact=all(not g[k]['active']['errors'] and not g[k]['active']['pending']
                  for k in ('old','base','gap','combined','front','back'))
        conflict=g['conflict']['active']
        control=all(any(g[k][m]['errors'] for k in ('gap','combined','front','back')) for m in ('near','project','fixed'))
        checks[n]=dict(core=exact and conflict['pending']==1944 and not conflict['errors'] and control,
                       counter=g['inverse']['active']['both']==1944)
    assert doc['checks']==checks and doc['keep']==all(v['core'] and v['counter'] for v in checks.values())
    print('Checked proposals, selected scopes, counterfactual targets, archived outputs and decisions.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
