"""Read conflicting reports and preserve explanations grouped by source or wording."""
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from reader_1269.train import read,save,digest,archive,SEEDS
from itertools import product
from collections import Counter
from faultask_1371.train import examples,encode
MAIN='either'
METHODS=('strict','one','sender','form',MAIN,'bare','trusted','oracle')
WORDS=('不同','相同')
LESSONS=[('旧表写着','复查发现'),('原记录为','核对结果为'),('当初填的是','实际查出的是'),
         ('上次说','现在确认'),('原来以为','复核后发现'),('原先记为','最终查明'),
         ('草稿上写着','本次核实为'),('早先报的是','查证后确认')]
CONTROL=[('旧表写着{}，现在确认{}。',1),('复查发现{}，原记录为{}。',0),('当初填的是{}，核对结果为{}。',1)]
NEW=[('初报{}，查验结果为{}。',1),('重新确认{}，原来写的是{}。',0),
     ('原记录为{}，经查应填{}。',1),('最终查明{}，草稿上写着{}。',0),
     ('这次比对显示{}，上回给的结论是{}。',0),('一开始有人说{}，复核后发现{}。',1)]


def formats():
    return [(a+'{}，'+b+'{}。',int(not swap)) for first,last in LESSONS
            for swap in (False,True) for a,b in [(last,first) if swap else (first,last)]]


def counts(s):
    return Counter(s[i:i+k] for k in range(1,8) for i in range(len(s)+1-k))


def predict(model,text):
    return int(round(1e6*sum(v*model.get(k,0.) for k,v in counts(text).items())))


def train():
    records=[(fmt.format(*values),1 if values[slot]==WORDS[1] else -1)
              for fmt,slot in formats() for values in product(WORDS,repeat=2)]
    assert len(set(s for s,y in records))==64
    xs=[counts(s) for s,y in records]
    lex=sorted(set().union(*xs))
    x=np.array([[r[k] for k in lex] for r in xs],float)
    w=x.T@np.linalg.solve(x@x.T+np.eye(len(x)),[y for s,y in records])
    model=dict(zip(lex,w.tolist()))
    probes=[]
    for fmt,slot in CONTROL+NEW:
        for values in product(WORDS,repeat=2):
            s=fmt.format(*values)
            assert s not in {p for p,y in records}
            probes.append([s,int(values[slot]==WORDS[1]),predict(model,s)])
    panels={p+'_'+c:[5961700+n,n,n*3//2,96] for p,n in [('six',6),('eight',8),('twelve',12)]
            for c in ['base','one','sender','novel','two']}
    panels['live']=[6961700,6,9,8]
    return dict(model=model,probes=probes,panels=panels)


def reports(name,args,j,r,model):
    u,n,k,_=args
    c=('novel' if j%2 else 'sender') if name=='live' else name.split('_')[1]
    rng=np.random.default_rng(u+10000+j)
    order=rng.permutation(k).tolist()
    fresh=rng.choice(len(NEW),2,replace=False).tolist()
    change=rng.integers(k)
    previous=rng.integers(2,size=k).tolist()
    trusted=rng.choice(n,3,replace=False).tolist()
    forms=CONTROL[:]
    if c in ('novel','two'):
        forms[0]=NEW[fresh[0]]
    if c=='two':
        forms[1]=NEW[fresh[1]]
    output=[]
    for i,l in enumerate(order):
        a,b,y=r['obs'][l]
        sender=i%3
        template=(sender+i//3)%3
        fmt,slot=forms[template]
        stated=y^int((c=='one' and i==change) or (c=='sender' and sender==0))
        values=[WORDS[previous[i]]]*2
        values[slot]=WORDS[stated]
        text=fmt.format(*values)
        output.append([a,b,sender,text,predict(model,text)])
    return output,[(q,int(q not in r['bad'])) for q in trusted]


def decide(old,now,items,confirmed,table):
    order=[(a,b) for a,b,*_ in items]+[(q,-1) for q,y in confirmed]
    full,bits,pos=encode(old,now,order,table)
    def ok(a,b,y):
        return pos[a,b] if y else full^pos[a,b]
    anchors=full
    for q,y in confirmed:
        anchors&=ok(q,-1,y)
    constraints=[]
    for a,b,s,text,score in items:
        constraints.append((ok(a,b,score>0),s,text.replace('不同','*').replace('相同','*')))
    def exclude(axis,target):
        pool=full
        for i,(mask,s,f) in enumerate(constraints):
            if (i,s,f)[axis]!=target:
                pool&=mask
        return pool
    def group(axis):
        pool=0
        for val in set((i,s,f)[axis] for i,(_,s,f) in enumerate(constraints)):
            pool|=exclude(axis,val)
        return pool
    src,phrasing=group(1),group(2)
    choices=dict(strict=exclude(0,-1),one=group(0),sender=src,form=phrasing,
                 either=src|phrasing,bare=src|phrasing,trusted=full)
    result={}
    for name,pool in choices.items():
        if name!='bare':
            pool&=anchors
        result[name]=dict(undo=[j for j,mask in enumerate(bits) if pool and not pool&~mask],
                          possible=pool.bit_count())
    return result


def run_panel(cfg,name,net,table,visible=None):
    args=cfg['panels'][name]
    output=[]
    for j,r in enumerate(examples(*args)):
        old,now=(r['old'],r['now']) if visible is None else visible[j]
        items,confirmed=reports(name,args,j,r,net)
        actions=decide(old,now,items,confirmed,table)
        oracle=[[a,b,0,'',2*y-1] for a,b,y in r['obs']]
        actions['oracle']=decide(old,now,oracle,confirmed,table)['strict']
        output.append(dict(**actions,reports=items,confirmed=[list(p) for p in confirmed]))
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
