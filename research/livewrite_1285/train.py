"""Select a destination using only text and the frozen learned paths."""
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from grounding_1284.train import previous,history,parent,read,digest,save,encode,clause,segment,terms

MAIN='agree'
ARMS=('oracle','none','first','raw','exact','contains','shared',MAIN)
KEY='normal/AB/nn/say'
SEEDS=(282000,283000)


def prompts(seed):
    x,y,z='上回查实的方位','现在推断的方向','当前核实的去向'
    requests=[
        ('要防止说'+y,'别忘记说'+x,2),
        ('别在免提模式下说'+x,'要先了解再说'+y,3),
        ('要说'+x,'要说'+y,0),
        ('要尽量防止跳过'+x,'别轻易忘记跳过'+y,3),
        ('要直接说'+z,'别直接说'+x,2),
        ('要按“防止”栏样式说'+y,'别按“忘记”栏样式说'+x,1),
        ('别跳过'+x,'要跳过'+y,0),
        ('要等车停止后说'+x,'别等车停止后说'+y,2),
        ('要说'+x,'要说'+y,3),
        ('要直接说'+x,'别直接说'+y,0),
        ('要停止说'+x,'别忘记说'+y,3),
        ('要说'+y,'别说'+x,1)]
    rev=int(seed==283000)
    return [dict(text='这项'+'，这项'.join([a,b][::1-2*rev])+'。',value=(v+rev)%4)
            for a,b,v in requests]


def gold():
    return [0,1,2,0,2,1,0,0,2,0,1,1]


def effect(s,rule,spec,mode,theta,path):
    sign=clause(s,spec['weights'],rule)
    if not sign:
        return 0
    raw=segment(s,spec['weights'],rule,'local')
    if mode=='exact' and raw in path['exact']:
        return sign*path['exact'][raw]
    if mode=='contains':
        match={v for w,v in path['exact'].items() if w in raw}
        if match:
            return sign*next(iter(match)) if len(match)==1 else 0
    w=path['shared'] if mode=='shared' else theta
    return sign*int(np.sign(1+sum(w.get(k,0.)*v for k,v in terms(raw).items())))


def route(texts,theta,spec,path,head):
    _,scores=encode(texts,[],head)
    outputs=[]
    for t,row in zip(texts,scores):
        classification=row.argmax(1).tolist()
        segments=t[:-1].split('，')
        decisions={'none':2,'first':classification[0]}
        branches={}
        for mode in ('raw','exact','contains','shared'):
            votes=[]
            for idx in spec['adaptive'][-1]:
                rule=spec['rules'][idx]
                a,b=[effect(s,rule,spec,mode,theta,path) for s in segments]
                votes.append(0 if a==1 and b==-1 else 1 if b==1 and a==-1 else 2)
            branches[mode]=votes
            decisions[mode]=classification[votes[0]] if max(votes)==min(votes)<2 else 2
        decisions[MAIN]=decisions['shared'] if decisions['shared']==decisions['contains'] else 2
        outputs.append(dict(choices=decisions,votes=branches,classes=classification))
    return outputs


def train():
    root=ROOT.parent/'grounding_1284/results'
    assert digest(root/'fit.json')==read(root/'records.json')['fit.json']
    path=read(root/'fit.json')['paths'][KEY]
    spec=history('fit.json')[KEY.rsplit('/',1)[0]]
    theta=previous('fit.json')[KEY]['models']['local']
    head=parent('fit.json')['extended/normal']
    result={}
    for seed in SEEDS:
        items=prompts(seed)
        out=route([r['text'] for r in items],theta,spec,path,head)
        result[str(seed)]=[dict(**r,**o) for r,o in zip(items,out)]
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
    print('Locked write decisions',len(result))
