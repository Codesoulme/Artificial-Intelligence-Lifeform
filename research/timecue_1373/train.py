"""Use one labeled disagreement to update a shared comparison of clause contexts."""
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from reader_1269.train import read,save,digest,archive,SEEDS
from itertools import product
from collections import Counter
from wordfault_1372.train import WORDS,CONTROL,NEW,formats,counts,examples,decide
MAIN='after'
READERS=('frozen','refit','before',MAIN,'opposite')
METHODS=READERS+('either','trusted','literal','oracle')
LESSON=('这次比对显示不同，上回给的结论是相同。',0)
CASES={
    'near':(['这次查得','这次给的结果为'],['上回查得','上回比对显示']),
    'far':(['现时检验发现','本轮测得'],['前次检验发现','上一轮测得']),
    'trap':(['对上回的说法重新核查后确认','旧表经本轮更正后为'],
            ['这次复查前的记录为','本轮更正前表上写的是'])}


def templates(family):
    if family=='train':
        return formats()
    if family=='old':
        return CONTROL+NEW
    return [(a+'{}，'+b+'{}。',k) for new,old in product(*CASES[family])
            for k,(a,b) in enumerate(((new,old),(old,new)))]


def labeled(family):
    return [(fmt.format(*words),int(words[index]==WORDS[1])) for fmt,index in templates(family)
            for words in product(WORDS,repeat=2)]


def split(s):
    a,b=s[:-1].split('，')
    return a[:-2],b[:-2],WORDS.index(a[-2:]),WORDS.index(b[-2:])


def difference(a,b):
    def features(p):
        return Counter(p[i:i+w] for w in (1,2,3) for i in range(len(p)-w+1))
    v=features(a)
    v.subtract(features(b))
    return v


def fit(rows,compare):
    xs=[]
    ys=[]
    for text,y in rows:
        if compare:
            a,b,x,z=split(text)
            if x==z:
                continue
            xs.append(difference(a,b))
            ys.append(1 if x==y else -1)
        else:
            xs.append(counts(text))
            ys.append(2*y-1)
    keys=sorted(set().union(*xs))
    matrix=np.array([[row[k] for k in keys] for row in xs],float)
    coef=matrix.T@np.linalg.solve(matrix@matrix.T+np.eye(len(xs)),ys)
    return dict(zip(keys,coef.tolist()))


def answer(model,text):
    a,b,x,z=split(text)
    delta=difference(a,b)
    row=counts(text)
    scores={}
    pred={}
    for m in READERS:
        compare=m not in ('frozen','refit')
        f=delta if compare else row
        v=round(1e6*sum(c*model[m].get(k,0.) for k,c in f.items()))
        scores[m]=v
        if not compare:
            pred[m]=int(v>0)
        elif x==z or v:
            pred[m]=x if v>=0 else z
        else:
            pred[m]=pred['frozen']
    return scores,pred


def train():
    base=labeled('train')
    extra=base+[LESSON]
    weights=dict(frozen=archive('wordfault_1372','fit.json')['model'],refit=fit(extra,False),
                 before=fit(base,True),after=fit(extra,True),opposite=fit(base+[(LESSON[0],1)],True))
    output={}
    seen=set()
    for family in ['train','old',*CASES]:
        output[family]=[]
        for text,y in labeled(family):
            assert text not in seen
            seen.add(text)
            scores,votes=answer(weights,text)
            output[family].append(dict(text=text,truth=y,scores=scores,votes=votes))
    panels={str(n)+'_'+family+'_'+c:[6061700+n,n,3*n//2,64] for n in [6,8,12]
            for family in CASES for c in ['clean','false']}
    panels['live']=[7061700,6,9,8]
    return dict(model=weights,panels=panels,probes=output)


def reports(name,args,j,r):
    u,n,k,_=args
    family,c=('near','false') if name=='live' else name.split('_')[1:]
    rng=np.random.default_rng(u+10000+j)
    order=rng.permutation(k).tolist()
    forms=rng.integers(8,size=k).tolist()
    previous=rng.integers(2,size=k).tolist()
    trusted=rng.choice(n,3,replace=False).tolist()
    out=[]
    options=templates(family)
    for i,l in enumerate(order):
        a,b,y=r['obs'][l]
        sender=i%3
        fmt,slot=options[forms[i]]
        stated=y^int(c=='false' and sender==0)
        pair=[WORDS[previous[i]]]*2
        pair[slot]=WORDS[stated]
        out.append([a,b,sender,fmt.format(*pair)])
    return out,[[q,int(q not in r['bad'])] for q in trusted]


def run_panel(cfg,name,net,table,visible=None):
    args=cfg['panels'][name]
    output=[]
    for j,r in enumerate(examples(*args)):
        old,now=(r['old'],r['now']) if visible is None else visible[j]
        items,confirmed=reports(name,args,j,r)
        answers=[answer(net,text)[1] for a,b,s,text in items]
        actions={}
        for m in READERS:
            stream=[[a,b,s,text,2*v[m]-1] for (a,b,s,text),v in zip(items,answers,strict=True)]
            masks=decide(old,now,stream,confirmed,table)
            actions[m]=masks['sender']
            if m==MAIN:
                actions.update(either=masks['either'],trusted=masks['trusted'])
        oracle=[[a,b,0,'',2*y-1] for a,b,y in r['obs']]
        actions['oracle']=decide(old,now,oracle,confirmed,table)['strict']
        fact={(a,b):y for a,b,y in r['obs']}
        noisy=name=='live' or name.endswith('_false')
        literal=[[a,b,s,t,2*(fact[a,b]^int(noisy and not s))-1] for a,b,s,t in items]
        actions['literal']=decide(old,now,literal,confirmed,table)['sender']
        output.append(dict(**actions,reports=items,confirmed=confirmed,votes=answers))
    return output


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
    print('Locked instructions',len(result))
