"""Fit a local mention ranker and keep individual convention parameters frozen."""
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
from recurring_1375.train import TAGS,WORDS,examples,decide,predict,scores
MAIN='active'
READERS=('frozen','first','last','rule',MAIN)
METHODS=READERS+('trusted','literal')
TRAIN=[
    '现名「{0}」原名「{1}」显示','原名「{1}」现名「{0}」显示',
    '曾用「{1}」现用「{0}」记录为','现用「{0}」曾用「{1}」记录为',
    '「{0}」（旧称「{1}」）记为','（旧称「{1}」）「{0}」记为',
    '「{1}」已改称「{0}」结果为','「{0}」原为「{1}」结果为',
    '依据「{0}」栏而非「{1}」栏填为','依据原称「{1}」的「{0}」栏填为',
    '“现名「{1}」”有误应查「{0}」为','「{0}」栏旁的“现名「{1}」”有误此栏为',
    '旧表“按「{1}」”已废止改为「{0}」后写着','核对「{0}」时忽略“按「{1}」”写着',
    '取「{0}」不用「{1}」查得','不用「{1}」取「{0}」查得']
FRAMES={
    'single':['请看「{0}」显示','「{0}」栏记录为'],
    'old':['「{0}」（原名「{1}」）显示','「{0}」（原名「{1}」）记录为'],
    'rename':['原名「{1}」改为「{0}」后显示','现用「{0}」旧称「{1}」查得',
              '先前叫「{1}」现在叫「{0}」结果为','「{0}」从前叫「{1}」结果为'],
    'quote':['“现用「{1}」”是误引请看「{0}」显示','查「{0}」时别信“现用「{1}」”结果为',
             '忽略“现名「{1}」”改查「{0}」记录为','现名「{0}」旁注“改为「{1}」”已撤回填为'],
    'three':['「{0}」（旧称「{1}」）旁的“按「{2}」”作废本栏为',
             '“现名「{2}」”有误现用「{0}」原名「{1}」结果为',
             '原名「{1}」旁注“改为「{2}」”有误改称「{0}」后为',
             '曾用「{1}」现名「{0}」忽略“现名「{2}」”填为']}
POOL=[s for frames in FRAMES.values() for s in frames]
HELD=('薄雾','潮汐档','河畔工坊')
TOKEN=re.compile('「([^」]+)」')


def candidates(clause):
    masked=TOKEN.sub('※',clause)
    return [(masked[:i],masked[i+1:]) for i,c in enumerate(masked) if c=='※']


def vector(left,right):
    return Counter(['L'+left[-k:] for k in range(1,min(6,len(left))+1)]+
                   ['R'+right[:k] for k in range(1,min(6,len(right))+1)])


def fit_rank():
    rows=[]
    for fmt in TRAIN:
        text=fmt.format('石','竹')
        gold=TOKEN.findall(text).index('石')
        coords=candidates(text)
        diff=vector(*coords[gold])
        diff.subtract(vector(*coords[1-gold]))
        rows.append(diff)
    keys=sorted(set().union(*rows))
    x=np.asarray([[r[k] for k in keys] for r in rows],float)
    w=x.T@np.linalg.solve(x@x.T+np.eye(len(rows)),np.ones(len(rows)))
    return dict(zip(keys,w.tolist()))


def rank(weights,clause):
    vals=[]
    rule=[]
    for l,r in candidates(clause):
        vals.append(round(1e6*sum(weights.get(k,0.) for k in vector(l,r))))
        inside=l.count('“')>l.count('”') or l.count('（')>l.count('）')
        rule.append(int(l.endswith(('现名','现用','改为','改称')))-
                    int(l.endswith(('原名','曾用','旧称','原为')))-int(inside))
    return vals,dict(first=0,last=len(vals)-1,rule=rule.index(max(rule)),active=vals.index(max(vals)))


def render(names,left,right,swap,x,y):
    a,b=names
    parts=[left.format(a,b,'旁列')+WORDS[x],right.format(b,a,'旁列')+WORDS[y]]
    return '，'.join(parts[::1-2*swap])+'。'


def encode(net,text):
    sections={m:[] for m in READERS}
    for clause in text[:-1].split('，'):
        names=TOKEN.findall(clause)
        _,selected=rank(net['rank'],clause[:-2])
        for m in READERS:
            sections[m].append(clause if m=='frozen' or len(names)==1 else '「'+names[selected[m]]+'」'+clause[-2:])
    return {m:scores(net['base'],'，'.join(v)+'。') for m,v in sections.items()}


def train():
    prior=archive('recurring_1375','fit.json')['model']
    net=dict(rank=fit_rank(),base=prior['base'],states=[z['active'] for z in prior['states']])
    roles={}
    personal={}
    for family,patterns in dict(train=TRAIN,**FRAMES).items():
        roles[family]=[]
        for fmt in patterns:
            for names in ([('石','竹','木')] if family=='train' else [HELD,(HELD[1],HELD[0],HELD[2])]):
                clause=fmt.format(*names)
                vals,selected=rank(net['rank'],clause)
                roles[family].append(dict(text=clause,gold=TOKEN.findall(clause).index(names[0]),scores=vals,picks=selected))
        if family=='train':
            continue
        personal[family]=[]
        for fmt,g,swap,x in product(patterns,range(3),range(2),range(2)):
            text=render(TAGS[g],fmt,fmt,swap,x,1-x)
            features=encode(net,text)
            truth=[x^((j>>g)&1) for j in range(64)]
            votes={m:[predict(state,features[m]) for state in net['states']] for m in READERS}
            personal[family].append(dict(text=text,truth=truth,votes=votes))
    panels={str(n)+'_'+c:[6361700+n,n,n*3//2,64] for n in [6,8,12] for c in ('clean','false')}
    panels['live']=[7361700,6,9,8]
    return dict(model=net,panels=panels,roles=roles,personal=personal)


def run_panel(cfg,name,net,table,visible=None):
    args=cfg['panels'][name]
    u,n,k,_=args
    output=[]
    for j,r in enumerate(examples(*args)):
        old,now=(r['old'],r['now']) if visible is None else visible[j]
        rng=np.random.default_rng(u+10000+j)
        order=rng.permutation(k).tolist()
        controls=rng.integers([3,len(POOL),len(POOL),2,2],size=(k,5)).tolist()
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
            pair[(j>>g)&1]=stated
            text=render(TAGS[g],POOL[h],POOL[h2],swap,*pair)
            items.append([a,b,sender,text])
            literal.append([a,b,sender,text,2*stated-1])
        answers=[]
        for a,b,s,text in items:
            f=encode(net,text)
            answers.append({m:predict(net['states'][j],f[m]) for m in READERS})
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
