"""Cohort-based feature induction with a binary answer channel."""
from pathlib import Path
import sys
import time
from itertools import combinations,product
from collections import defaultdict
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from retention_1280.train import stream,parent,encode,objective,rewrite,read,save,digest

MAIN='active'
CHOICES=('nn','nr','rn','rr')
BASE=ROOT.parent/'retention_1280/results'


def archive(k):
    assert digest(BASE/k)==read(BASE/'records.json')[k]
    return read(BASE/k)


def pool():
    prior,addr=stream()
    cases=[]
    for index,style in enumerate(('synA','synB')):
        rows=[rewrite(r,style) for r in prior['old'][28:64]]
        cases.append(sorted(rows,key=lambda r:r['text']))
    return [(r['text'],addr[i%4] if i>=4 else [addr[i%4][0]]*2+[-1],kind,r)
            for i,pair in enumerate(zip(*cases,strict=True)) for kind,r in enumerate(pair)]


def discover(texts,vocab):
    hits=defaultdict(dict)
    for i,t in enumerate(texts):
        chunks=t[:-1].split('，')
        words=[[a+b for a,b in zip(s,s[1:])] for s in chunks]
        for w in set(words[0]+words[1])-set(vocab):
            hits[w][i]=0 if words[0].count(w)+words[1].count(w)!=1 else (1 if w in words[0] else -1)
    found=[]
    occupied=set()
    for a,b in combinations(sorted(hits),2):
        if len(hits[a])<8 or hits[a].keys()!=hits[b].keys():
            continue
        if all(v and hits[b][i]==-v for i,v in hits[a].items()):
            assert not occupied.intersection(hits[a])
            occupied.update(hits[a])
            found.append(dict(pair=[a,b],indices=sorted(hits[a])))
    return found


def query(texts,tables,source,groups,reply,fixed=False):
    _,z=encode(texts,[],source)
    best=z.argmax(axis=2)
    margins=np.diff(np.sort(z,axis=2)[:,:,1:],axis=2).reshape(len(z),2).min(axis=1)
    trace=[]
    for group in groups:
        eligible=[]
        for i in group['indices']:
            a,b=[tables[i][v] for v in best[i]]
            if a!=b and min(a,b)>=0:
                eligible.append(i)
        if not eligible and not fixed:
            trace.append(None)
            continue
        i=group['indices'][0] if fixed else min(eligible,key=lambda j:(-margins[j],j))
        proposal=tables[i][best[i,0]]
        assert proposal>=0
        yes=reply(i,proposal)
        record=dict(i=i,value=proposal,yes=yes,word=None)
        if i in eligible:
            segment=texts[i][:-1].split('，')[int(not yes)]
            token,=[w for w in group['pair'] if w in segment]
            record.update(word=token,label=int(best[i,int(not yes)]))
        trace.append(record)
    return trace


def update(start,groups,trace):
    states=[]
    delta={}
    for group,rec in zip(groups,trace,strict=True):
        if rec and rec['word']:
            for token in group['pair']:
                assert token not in start['vocab']
                delta[token]=3. if rec['word']==token else -3.
        states.append(dict(delta))
    return states


def gradient(start,source,records,history):
    rows=records+history
    texts=[r[0] for r in rows]
    y=np.array([r[1] for r in rows])
    new=sorted({a+b for t in texts for s in t[:-1].split('，') for a,b in zip(s,s[1:])}|
               {c for t in texts for c in t if c not in '，。'})
    vocab=start['vocab']+[w for w in new if w not in start['vocab']]
    n=len(vocab)-len(start['w'])
    w=np.pad(np.array(start['w']),(0,n))
    base=w.copy()
    q=np.pad(np.array(start['basis']),((0,0),(0,n)))
    d,z=encode(texts,vocab,source)
    for _ in range(200):
        _,grad=objective(d,z,w,y)
        if not history:
            grad-=q.T@(q@grad)
        w-=0.8*grad
    return {word:float(v) for word,v in zip(vocab,w-base) if v!=0}


def train():
    heads=parent('fit.json')
    weights=archive('fit.json')
    prior,_=stream()
    cases=pool()
    texts=[r[0] for r in cases]
    result={}
    for task,order in product(('normal','reverse'),('AB','BA')):
        start=weights[task+'/'+order+'/project'][-1]
        source=heads['extended/'+task]
        groups=discover(texts,start['vocab'])
        assert len(groups)==2
        history=[(r['text'],r[task]) for k in ['old',*order] for r in prior[k]]
        assert len(history)==352
        for code in CHOICES:
            row=dict(groups=groups)
            for policy in ('active','fixed','same'):
                tables=[a if policy!='same' else [a[0],a[0],-1] for _,a,_,_ in cases]
                def answer(i,v):
                    _,_,idx,r=cases[i]
                    return tables[i][r['normal' if code[idx]=='n' else 'reverse']]==v
                trace=query(texts,tables,source,groups,answer,policy=='fixed')
                row[policy]=dict(trace=trace,states=update(start,groups,trace))
            records=[(texts[r['i']],r['label']) for r in row['active']['trace'] if r and r['word']]
            assert len(records)==2
            for method,examples in [('project',[]),('replay',history)]:
                row[method]=gradient(start,source,records,examples)
            result['/'.join((task,order,code))]=row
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
    print('Locked binary updates',len(result))
