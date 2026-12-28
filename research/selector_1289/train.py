"""Learn a selector on four disjoint word families. No evaluation answers used."""
from pathlib import Path
from collections import Counter
import sys
import time
import re
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from transfer_1287.train import KEY,SEEDS,read,save,digest,history,parent,observe,similarity,SUPPORT,TEST,HARD

MAIN='context'
ARMS=('oracle','whole','recent','unquoted','bag','swap','table',MAIN)
FAMILIES=[('暂停','广播'),('中止','比赛'),('结束','会议'),('取消','航班')]
WORDS=TEST+HARD+(
    '等车停止后按“停止”栏样式','停止按“等车停止后”栏样式',
    '在“停止”栏旁等车停止后','在“等车停止后”栏旁立即停止',
    '等车停止后在广播里','等车停止后停止公开',
    '等车辆完全停止以后再','等车停止后按“停止”栏要求立即停止',
    '趁车辆停止时','停止在车里')


WORDS=tuple(WORDS[i] for i in [0,13,6,5,7,12,10,4,15,14,9,3,2,17,16,1,19,18,8,11])


def examples():
    # Each tuple supplies a complete modifier and a binary response to
    # the positive-first "say" prompt (0 history, 1 estimate).
    rows=[]
    for key,noun in FAMILIES:
        wait='等'+noun+key+'后'
        for span in [wait,wait+'再','在'+noun+key+'以后',wait+'公开',
                     wait+'按“'+key+'”栏样式','按“'+key+'”栏样式'+wait]:
            rows.append((span,key,0))
        for span in [key,'马上'+key,key+'公开',wait+'马上'+key,
                     key+'按“'+wait+'”栏样式','按“'+wait+'”栏样式'+key]:
            rows.append((span,key,1))
    return rows


def features(span,stem,bag):
    text='^'+span.replace(stem,'@')+'$'
    return Counter(text[i:i+n] for n in range(1,2 if bag else 4) for i in range(len(text)-n+1))


def learn(bag):
    rows=examples()
    vectors=[features(s,k,bag) for s,k,_ in rows]
    names=sorted(set().union(*vectors))
    x=np.array([[v[k] for k in names] for v in vectors],dtype=float)
    y=np.array([2*z-1 for _,_,z in rows])
    alpha=np.linalg.solve(x@x.T+np.eye(len(rows)),y)
    w=x.T@alpha
    return dict(weights=dict(zip(names,w.tolist())),mistakes=int(((x@w>0)!=(y>0)).sum()))


def predict(model,span,stem,bag):
    return sum(n*model['weights'].get(k,0.) for k,n in features(span,stem,bag).items())


def recent(span,support):
    hits=[(span.rfind(w)+len(w),len(w),i) for i,w in enumerate(support) if w in span]
    return max(hits)[2] if hits else None


def texts(turn):
    x,y='上回查实的方位','现在推断的方向'
    def pair(word,verb,flip,order):
        a,b=(y,x) if flip else (x,y)
        clauses=['这项要'+word+verb+a,'这项别'+word+verb+b]
        return '，'.join(clauses[::-1] if order else clauses)+'。'
    return [pair(w,'说',False,turn) for w in SUPPORT[::1-2*turn]]+[
        pair(w,'跳过',bool(i//2%2)^bool(turn),bool((i+i//2)%2)^bool(turn)) for i,w in enumerate(WORDS)]


def train():
    spec=history('fit.json')[KEY.rsplit('/',1)[0]]
    head=parent('fit.json')['extended/normal']
    models={k:learn(k=='bag') for k in ('bag','context')}
    result=dict(models=models,examples=examples())
    result['examples']=[list(r) for r in result['examples']]
    for turn,seed in enumerate(SEEDS):
        seq=texts(turn)
        obs=observe(seq,head,spec)
        support=[z[0] for z in obs[:2]]
        stem=min(support,key=len)
        assert stem in max(support,key=len) and all(stem not in w for w,_,_ in examples())
        units=[]
        for text,(clean,sign,l,r) in zip(seq,obs):
            span=re.fullmatch('这项[要别](.*?)(说|跳过).*',text.split('，')[0])[1]
            assert re.sub('“[^”]*”','',span)==clean
            opts=[l,r] if sign==1 else [r,l]
            assert sorted(opts)==[0,1]
            sims=[similarity(clean,s) for s in support]
            slots={'whole':int(np.argmax(sims)) if sims[0]!=sims[1] else None,
                   'recent':recent(span,support),'unquoted':recent(clean,support)}
            scores={k:predict(m,span,stem,k=='bag') for k,m in models.items()}
            for k,score in scores.items():
                slots[k]=support.index(stem if score>0 else max(support,key=len)) if score else None
            units.append(dict(text=text,span=span,clean=clean,options=opts,slots=slots,scores=scores))
        result[str(seed)]=units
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
