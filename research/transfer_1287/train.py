"""Freeze the surface analysis and nearest exemplars without the answers."""
from pathlib import Path
import sys
import time
import math
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from livewrite_1285.train import KEY,SEEDS,previous,history,parent,read,save,digest,terms,route
from grounding_1284.train import observe

MAIN='memory'
ARMS=('oracle','frozen','sentence','table','swap','noise0','noise1',MAIN)
SUPPORT=('等车停止后','停止')
TEST=('等车停止后','停止','等雨停止后','立即停止','等车停稳后','暂时停止')
HARD=('在车停止以后','等车停止后立即停止','等工作停止后','当场停止')


def similarity(x,y):
    a,b=terms(x),terms(y)
    def dot(u,v):
        return sum(n*v[k] for k,n in u.items())
    return dot(a,b)/math.sqrt(dot(a,a)*dot(b,b))


def texts(turn):
    x,y='上回查实的方位','现在推断的方向'
    def pair(word,verb,flip,order):
        a,b=(y,x) if flip else (x,y)
        clauses=['这项要'+word+verb+a,'这项别'+word+verb+b]
        return '，'.join(clauses[::-1] if order else clauses)+'。'
    support=[pair(w,'说',False,turn) for w in SUPPORT[::1-2*turn]]
    novel=[pair(w,'跳过',bool(i//2%2)^bool(turn),bool((i+i//2)%2)^bool(turn)) for i,w in enumerate(TEST+HARD)]
    return support+novel


def train():
    path=read(ROOT.parent/'grounding_1284/results/fit.json')['paths'][KEY]
    spec=history('fit.json')[KEY.rsplit('/',1)[0]]
    theta=previous('fit.json')[KEY]['models']['local']
    head=parent('fit.json')['extended/normal']
    result={}
    for turn,seed in enumerate(SEEDS):
        seq=texts(turn)
        features=observe(seq,head,spec)
        frozen=route(seq,theta,spec,path,head)
        out=[]
        for text,(span,sign,l,r),old in zip(seq,features,frozen):
            scores=[similarity(span,w[0]) for w in features[:2]]
            pair=[l,r] if sign>0 else [r,l]
            assert sorted(pair)==[0,1]
            out.append(dict(text=text,span=span,options=pair,frozen=old['choices']['agree'],
                            similarity=scores,slot=scores.index(max(scores)) if scores[0]!=scores[1] else None))
        result[str(seed)]=out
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
