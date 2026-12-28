"""Acquire individual two-clause conventions with a shared question budget."""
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
READERS=('frozen','order','always','full',MAIN,'table')
METHODS=READERS+('trusted','literal')
TAGS=(('桐签','棠签'),('菱册','荷册'),('松栏','柏栏'))
TEACH=(('填为','填为'),('注明','注明'),('记录为','写的是'),('写的是','记录为'),
       ('所示为','标注为'),('标注为','所示为'))
TRANSFER=(('写的是','填为'),('注明','记录为'),('比对显示','给的结论是'),('核实后记作','检验发现'))


def sentence(group,tails,reverse,pair):
    parts=[x+y+WORDS[z] for x,y,z in zip(TAGS[group],tails,pair)]
    return '，'.join(parts[::-1] if reverse else parts)+'。'


def cards(turn):
    rng=np.random.default_rng(8161740+turn)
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


def choose(base,texts):
    vectors=[restrict(base,scores(base,s)[4]) for s in texts]
    keys=sorted(set().union(*vectors))
    x=np.array([[row.get(k,0) for k in keys] for row in vectors],float)
    x/=np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-15)
    sim=np.rint(1e6*abs(x@x.T)).astype(int)
    covered=np.zeros(len(texts),int)
    picks=[]
    known=set()
    table=[]
    for i,s in enumerate(texts):
        tag=s[:2]
        if tag not in known:
            table.append(i)
            known.update(w[:2] for w in s.split('，'))
    for _ in range(3):
        gain=np.maximum(sim-covered,0).sum(1)
        gain[picks]=-1
        winner=int(gain.argmax())
        picks.append(winner)
        covered=np.maximum(covered,sim[winner])
    return dict(frozen=[],order=[0,1,2],always=picks,full=picks,active=picks,table=table)


def predict(state,features):
    a,b,x,z,vector,raw,fallback=features
    if x==z:
        return x
    if a[:2] in state['lookup']:
        return x if state['lookup'][a[:2]] else z
    v=round(1e6*(raw+sum(state['delta'].get(k,0.)*c for k,c in vector.items())))
    return (x if v>0 else z) if v else fallback


def adapt(base,texts,ask,mode,order):
    delta=Counter()
    lookup={}
    trace=[]
    for i in order:
        a,b,x,z,vec,raw,fallback=scores(base,texts[i])
        assert x!=z
        score=raw+sum(delta[k]*c for k,c in vec.items())
        v=round(score*1e6)
        y=ask(i)
        target=1 if y==x else -1
        changed=False
        if mode=='table':
            lookup[a[:2]]=int(y==x)
            lookup[b[:2]]=int(y==z)
        elif mode=='always' or v*target<=0:
            free=vec if mode=='full' else restrict(base,vec)
            norm=sum(c*c for c in free.values())
            if norm:
                for k,c in free.items():
                    delta[k]+=(target-score)*c/norm
                changed=True
        trace.append([i,v,y,int(changed)])
    return dict(delta=dict(delta),lookup=lookup,trace=trace)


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
        orders=choose(base,texts)
        for code in range(8):
            def ask(i):
                _,g,x=deck[i]
                return x^convention(code,g)
            person={m:adapt(base,texts,ask,m,orders[m]) for m in READERS}
            states.append(person)
            counts_by_method={}
            for m,state in person.items():
                groups={deck[i][1] for i in orders[m]}
                loss=unseen=0
                for s,y,g in exam(code):
                    if predict(state,tests[s])!=y:
                        loss+=1
                        unseen+=int(g not in groups)
                damage=sum(predict(person['frozen'],v)==y and predict(state,v)!=y for v,y in regression)
                counts_by_method[m]=dict(groups=len(groups),changes=sum(row[3] for row in state['trace']),
                           missed=loss,noquery=unseen,damage=damage)
            metrics.append(counts_by_method)
    panels={str(n)+'_'+c:[6161700+n,n,n*3//2,64] for n in [6,8,12] for c in ('clean','false')}
    panels['live']=[7161740,6,9,8]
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
