"""Ground a shared name reader in independently verified facts from other individuals."""
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from reader_1269.train import read,save,digest,archive,SEEDS
from itertools import product
from collections import Counter
import re
from mention_1376.train import TAGS,WORDS,examples,decide,predict,scores,render,rank,TOKEN,TRAIN,POOL
MAIN='active'
MODES=('pooled','current','self',MAIN)
READERS=('frozen',*MODES,'lookup')
METHODS=READERS+('trusted','literal')
HISTORY=['「{0}」从前叫「{1}」结果为','「{1}」后来换成「{0}」读数为',
         '「{0}」的前身是「{1}」显示','「{1}」是「{0}」的旧名本栏为',
         '别查「{1}」改查「{0}」填为','只查「{0}」别查「{1}」结果为',
         '“当前「{1}」”已失效改用「{0}」记录为','以「{0}」为准忽略“当前「{1}」”查得']
REWRITE=['表中「{0}」从前叫「{1}」记录为','「{1}」后来换成「{0}」查得',
         '核实「{0}」的前身是「{1}」结果为','「{1}」是「{0}」的旧名现填为',
         '本次别查「{1}」改查「{0}」读数为','只查「{0}」别查「{1}」填为',
         '“当前「{1}」”已失效改用「{0}」结果为','以「{0}」为准忽略“当前「{1}」”记录为']
COMPOSE=['「{0}」从前叫「{1}」现名一栏填为','原先的「{1}」后来换成「{0}」显示',
         '「{0}」旧时称作「{1}」读数为','从「{1}」换到「{0}」后记为',
         '“现用「{1}」”是误引改用「{0}」查得','只查「{0}」忽略“现名「{1}」”结果为',
         '旧名「{1}」不是本次要查的「{0}」本栏显示','本次要查「{0}」而非旧名「{1}」记为']
TEST=REWRITE+COMPOSE


def frame(clause):
    return TOKEN.sub('※',clause)


def row(mask,k):
    parts=mask.split('※')
    assert len(parts)==3
    out=Counter()
    for i in range(2):
        left,right='※'.join(parts[:i+1]),'※'.join(parts[i+1:])
        for width in range(1,7):
            if len(left)>=width:
                out['L'+left[-width:]]+=1 if i==k else -1
            if len(right)>=width:
                out['R'+right[:width]]+=1 if i==k else -1
    return out


def episode(j,r):
    rng=np.random.default_rng(8561770+j)
    person=8*(j//4%8)+(0,3,5,6)[j%4]
    checked=[[i,r['old'][i] if i in r['bad'] else r['now'][i]]
             for i in rng.choice(6,3,replace=False).tolist()]
    senders=rng.permutation([0]*5+[1,1,2,2]).tolist()
    controls=rng.integers([3,8,2,2],size=(9,4)).tolist()
    items=[]
    for (a,b,y),who,(g,h,swap,past) in zip(r['obs'],senders,controls,strict=True):
        pair=[past,past]
        pair[(person>>g)&1]=y^int(who==0)
        text=render(TAGS[g],HISTORY[h],HISTORY[h],swap,*pair)
        items.append([a,b,who,text])
    return dict(checked=checked,now=r['now'],person=person,items=items)


def interpret(net,person,text,indices):
    parts=[]
    for clause,i in zip(text[:-1].split('，'),indices,strict=True):
        name=TOKEN.findall(clause)[i]
        parts.append('「'+name+'」'+clause[-2:])
    return predict(net['states'][person],scores(net['base'],'，'.join(parts)+'。'))


def sign(value):
    return int(value>0)-int(value<0)


def collect(net,observations):
    ballots={m:{} for m in MODES}
    eligible=informative=0
    for record in observations:
        known=dict(record['checked'])
        for a,b,who,text in record['items']:
            if a not in known or b not in known:
                continue
            eligible+=1
            left,right=text[:-1].split('，')
            pattern=frame(left[:-2])
            assert pattern==frame(right[:-2])
            if left[-2:]==right[-2:]:
                continue
            x,z=[interpret(net,record['person'],text,[i,i]) for i in [0,1]]
            if x==z:
                continue
            informative+=1
            current=record['now']
            guess=rank(net['weights']['frozen'],left[:-2])[1]['active']
            for m in MODES:
                truth=(current[a]==current[b] if m=='current' else (x,z)[guess] if m=='self' else known[a]==known[b])
                ballots[m].setdefault(pattern,[0,0,0])[who]+=1 if x==truth else -1
    rules={}
    for m,group in ballots.items():
        rules[m]={}
        for f,v in group.items():
            if m=='pooled':
                vote=sign(sum(v))
            else:
                vote=int(sum(x>0 for x in v)>=2)-int(sum(x<0 for x in v)>=2)
            if vote:
                rules[m][f]=int(vote<0)
    return dict(eligible=eligible,informative=informative,ballots=ballots,rules=rules)


def refit(base,rules):
    if not rules:
        return base.copy()
    vectors=[row(f,rules[f]) for f in sorted(rules)]
    keys=sorted(set().union(*vectors))
    x=np.array([[r[k] for k in keys] for r in vectors],float)
    w=np.asarray([base.get(k,0) for k in keys])
    updated=w+x.T@np.linalg.solve(x@x.T+np.eye(len(x)),1-x@w)
    return dict(base,**dict(zip(keys,updated.tolist())))


def select(net,clause):
    result={m:rank(w,clause)[1]['active'] for m,w in net['weights'].items()}
    result['lookup']=net['lookup'].get(frame(clause),result['frozen'])
    return result


def train():
    old=archive('mention_1376','fit.json')['model']
    net=dict(base=old['base'],states=old['states'],weights=dict(frozen=old['rank']))
    visible=[episode(j,r) for j,r in enumerate(examples(8461770,6,9,384))]
    signal=collect(net,visible)
    for m,rules in signal['rules'].items():
        net['weights'][m]=refit(old['rank'],rules)
    net['lookup']=signal['rules'][MAIN]
    tests={}
    for family,patterns in dict(old=TRAIN+POOL,history=HISTORY,rewrite=REWRITE,compose=COMPOSE).items():
        tests[family]=[]
        for pattern in patterns:
            clause=pattern.format('晨光印','绢云簿','空白项')
            tests[family].append(dict(text=clause,gold=TOKEN.findall(clause).index('晨光印'),votes=select(net,clause)))
    assert len(set(frame(z['text']) for f in ('history','rewrite','compose') for z in tests[f]))==24
    panels={str(n)+'_'+c:[6461700+n,n,n*3//2,32] for n in [6,8,12] for c in ('clean','false')}
    panels['live']=[7461700,6,9,8]
    return dict(model=net,panels=panels,signal=signal,history=visible,tests=tests)


def run_panel(cfg,name,net,table,visible=None):
    args=cfg['panels'][name]
    u,n,k,_=args
    output=[]
    for j,r in enumerate(examples(*args)):
        person=8*(j//4)+(1,2,4,7)[j%4]
        old,now=(r['old'],r['now']) if visible is None else visible[j]
        rng=np.random.default_rng(u+10000+j)
        order=rng.permutation(k).tolist()
        controls=rng.integers([3,len(TEST),len(TEST),2,2],size=(k,5)).tolist()
        q=rng.choice(n,3,replace=False).tolist()
        confirmed=[[i,int(i not in r['bad'])] for i in q]
        items=[]
        literal=[]
        for i,l in enumerate(order):
            a,b,y=r['obs'][l]
            sender=i%3
            stated=y^int(not name.endswith('_clean') and not sender)
            g,h,h2,swap,past=controls[i]
            pair=[past,past]
            pair[(person>>g)&1]=stated
            text=render(TAGS[g],TEST[h],TEST[h2],swap,*pair)
            items.append([a,b,sender,text])
            literal.append([a,b,sender,text,2*stated-1])
        answers=[]
        for a,b,s,text in items:
            f=[select(net,clause[:-2]) for clause in text[:-1].split('，')]
            answers.append({m:interpret(net,person,text,[q[m] for q in f]) for m in READERS})
        actions={}
        for m in READERS:
            stream=[item+[2*v[m]-1] for item,v in zip(items,answers,strict=True)]
            actions[m]=decide(old,now,stream,confirmed,table)['sender']
        masks=decide(old,now,literal,confirmed,table)
        actions.update(literal=masks['sender'],trusted=masks['trusted'])
        output.append(dict(**actions,person=person,reports=items,confirmed=confirmed,votes=answers))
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
