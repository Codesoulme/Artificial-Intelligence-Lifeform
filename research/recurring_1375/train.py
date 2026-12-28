"""Discover paired recurring fragments and test whether confirmations need to be learned."""
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from reader_1269.train import read,save,digest,archive,SEEDS
from itertools import product
from collections import Counter
from timecue_1373.train import WORDS,split,difference,counts,examples,decide
MAIN='active'
READERS=('frozen','order','skip','add','all','prior',MAIN,'table')
METHODS=READERS+('trusted','literal')
TAGS=(('鹭','鹊'),('松岭卷','松泉卷'),('北岸手记','北港手记'))
TEACH=(('「{}」列记录为','「{}」列填为'),('在「{}」栏写着','在「{}」栏注明'),
       ('看「{}」一栏是','看「{}」一栏的结果是'),('表中「{}」项标注为','表中「{}」项记为'),
       ('按「{}」给出的结论是','按「{}」查到的是'),('「{}」显示','「{}」核实为'))
TRANSFER=(('查「{}」栏可见','查「{}」栏记录为'),('复查表中「{}」一项填为','复查表中「{}」一项显示'),
          ('「{}」栏写的是','「{}」栏给出的结果为'),
          ('「{}」（原名「{}」）显示','「{}」（原名「{}」）记录为'))


def sentence(group,tails,reverse,pair):
    names=TAGS[group]
    parts=[tails[i].format(names[i],names[1-i])+WORDS[pair[i]] for i in range(2)]
    return '，'.join(parts[::-1] if reverse else parts)+'。'


def cards(turn):
    rng=np.random.default_rng(8261750+turn)
    deck=[]
    for group in range(3):
        for tails in TEACH:
            reverse,x=rng.integers(2,size=2).tolist()
            deck.append((sentence(group,tails,reverse,(x,1-x)),group,x))
    rng.shuffle(deck)
    return deck


def convention(code,g):
    return (code>>g)&1


def scores(base,text):
    a,b,x,z=split(text)
    vector=difference(a,b)
    raw=sum(base['before'].get(k,0.)*v for k,v in vector.items())
    fallback=int(round(sum(base['frozen'].get(k,0.)*v for k,v in counts(text).items())*1e6)>0)
    return a,b,x,z,vector,raw,fallback


def restrict(base,vector):
    return {k:v for k,v in vector.items() if v and k not in base['before']}


def recurring(vectors):
    keys=sorted(set().union(*vectors))
    signatures={k:tuple(row.get(k,0) for row in vectors) for k in keys}
    available=set(signatures.values())
    support={k:sum(x!=0 for x in col) for k,col in signatures.items()
             if tuple(-x for x in col) in available}
    result=[]
    for row in vectors:
        top=max([2]+[support.get(k,0) for k in row])
        result.append({k:c for k,c in row.items() if support.get(k,0)==top})
    return result


def cover(vectors):
    keys=sorted(set().union(*vectors))
    x=np.array([[row.get(k,0) for k in keys] for row in vectors],float)
    x/=np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-15)
    sim=np.rint(1e6*abs(x@x.T)).astype(int)
    covered=np.zeros(len(vectors),int)
    picks=[]
    for _ in range(3):
        gain=np.maximum(sim-covered,0).sum(1)
        gain[picks]=-1
        winner=int(gain.argmax())
        picks.append(winner)
        covered=np.maximum(covered,sim[winner])
    return picks


def tag(text):
    return text.split('「',1)[1].split('」',1)[0] if '「' in text else ''


def choose(base,texts):
    vectors=[restrict(base,scores(base,s)[4]) for s in texts]
    sparse=recurring(vectors)
    picks=cover(sparse)
    seen=set()
    table=[]
    for i,text in enumerate(texts):
        if tag(text) not in seen:
            table.append(i)
            seen.update(map(tag,text.split('，')))
    return dict(frozen=[],order=[0,1,2],skip=picks,add=picks,all=picks,prior=cover(vectors),
                active=picks,table=table),sparse


def predict(state,features):
    a,b,x,z,vector,raw,fallback=features
    if x==z:
        return x
    if tag(a) in state['lookup']:
        return x if state['lookup'][tag(a)] else z
    local=sum(state['delta'].get(k,0.)*c for k,c in vector.items())
    if state['combine']:
        v=round(1e6*(raw+local))
    else:
        v=round(1e6*local) or round(1e6*raw)
    return (x if v>0 else z) if v else fallback


def adapt(base,texts,ask,mode,order,sparse):
    delta=Counter()
    lookup={}
    trace=[]
    combine=mode in ('prior','add')
    for i in order:
        a,b,x,z,vec,raw,fallback=scores(base,texts[i])
        assert x!=z
        local=sum(delta[k]*c for k,c in vec.items())
        v=round((raw+local)*1e6) if combine else round(local*1e6) or round(raw*1e6)
        y=ask(i)
        target=1 if y==x else -1
        changed=False
        if mode=='table':
            lookup[tag(a)]=int(y==x)
            lookup[tag(b)]=int(y==z)
        elif mode not in ('prior','skip') or v*target<=0:
            free=restrict(base,vec) if mode in ('prior','all') else sparse[i]
            norm=sum(c*c for c in free.values())
            if norm:
                for k,c in free.items():
                    delta[k]+=(target-local-(raw if combine else 0))*c/norm
                changed=True
        trace.append([i,v,y,int(changed),round(raw*1e6),target])
    return dict(delta=dict(delta),lookup=lookup,trace=trace,combine=combine)


def exam(code):
    for group,tails,swap,pair in product(range(3),TRANSFER,(0,1),product(range(2),repeat=2)):
        yield sentence(group,tails,swap,pair),pair[convention(code,group)],group


def train():
    old=archive('timecue_1373','fit.json')
    base={m:old['model'][m] for m in ('before','frozen')}
    regression=[(scores(base,r['text']),r['truth']) for group in old['probes'].values() for r in group]
    tests={s:scores(base,s) for s,y,g in exam(0)}
    states=[]
    metrics=[]
    decks=[]
    for turn in range(8):
        deck=cards(turn)
        texts=[row[0] for row in deck]
        assert not set(texts)&tests.keys()
        decks.append(texts)
        orders,sparse=choose(base,texts)
        for code in range(8):
            def ask(i):
                _,g,x=deck[i]
                return x^convention(code,g)
            person={m:adapt(base,texts,ask,m,orders[m],sparse) for m in READERS}
            states.append(person)
            counts_by_method={}
            for m,state in person.items():
                groups={deck[i][1] for i in orders[m]}
                loss=unseen=alias=0
                for s,y,g in exam(code):
                    if predict(state,tests[s])!=y:
                        loss+=1
                        alias+=int("原名" in s)
                        unseen+=int(g not in groups)
                damage=sum(predict(person['frozen'],v)==y and predict(state,v)!=y for v,y in regression)
                counts_by_method[m]=dict(groups=len(groups),changes=sum(row[3] for row in state['trace']),
                           missed=loss,noquery=unseen,damage=damage,alias=alias,
                           positive=sum(z[4]*z[5]>0 for z in state['trace']),
                           negative=sum(z[4]*z[5]<0 for z in state['trace']))
            metrics.append(counts_by_method)
    panels={str(n)+'_'+c:[6261700+n,n,n*3//2,64] for n in [6,8,12] for c in ('clean','false')}
    panels['live']=[7261700,6,9,8]
    return dict(panels=panels,model=dict(base=base,states=states),metrics=metrics,decks=decks)


def run_panel(cfg,name,net,table,visible=None):
    args=cfg['panels'][name]
    u,n,k,_=args
    output=[]
    for j,r in enumerate(examples(*args)):
        old,now=(r['old'],r['now']) if visible is None else visible[j]
        rng=np.random.default_rng(u+10000+j)
        order=rng.permutation(k).tolist()
        controls=rng.integers([3,4,2,2],size=(k,4)).tolist()
        q=rng.choice(n,3,replace=False).tolist()
        confirmed=[[i,int(i not in r['bad'])] for i in q]
        items=[]
        literal=[]
        for i,l in enumerate(order):
            a,b,y=r['obs'][l]
            sender=i%3
            stated=y^int(not name.endswith('_clean') and not sender)
            g,h,swap,past=controls[i]
            pair=[past,past]
            pair[convention(j%8,g)]=stated
            text=sentence(g,TRANSFER[h],swap,pair)
            items.append([a,b,sender,text])
            literal.append([a,b,sender,text,2*stated-1])
        answers=[]
        for a,b,s,text in items:
            f=scores(net['base'],text)
            answers.append({m:predict(net['states'][j][m],f) for m in READERS})
        actions={}
        for m in READERS:
            stream=[item+[2*v[m]-1] for item,v in zip(items,answers,strict=True)]
            actions[m]=decide(old,now,stream,confirmed,table)['sender']
        masks=decide(old,now,literal,confirmed,table)
        actions.update(literal=masks['sender'],trusted=masks['trusted'])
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
